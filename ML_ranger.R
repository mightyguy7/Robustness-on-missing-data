for (p in c("caret","ranger","dplyr","stringr","psych","doParallel","mice"))
  suppressPackageStartupMessages(library(p, character.only = TRUE))

CV_FOLDS       <- 10
TUNE_LEN       <- 5
MIN_TRAIN_ROWS <- 20

ALLOWED_MODELS <- c("ranger")
default_model <- function(model, classification) {
  if (is.null(model) || length(model) != 1 || !(model %in% ALLOWED_MODELS))
    stop("model must be 'ranger'")
  model
}
pre_proc <- function(model) NULL

safe <- function(expr, label = "") {
  tryCatch(expr, error = function(e) {
    msg <- conditionMessage(e)
    if (grepl("could not find function|is required|there is no package|object '.*' not found|NA predictions", msg))
      stop("ENVIRONMENT ERROR (run stopped): ", msg, call. = FALSE)
    message("Training failed for ", label, ": ", msg)
    NULL
  })
}

start_cluster <- function() {
  cl <- makeCluster(max(1, detectCores() %/% 2))
  registerDoParallel(cl)
  clusterEvalQ(cl, { library(ranger); library(caret) })
  cl
}

ml_all <- function(df_list, indices = NULL, filename, df_test_list = NULL, model = NULL){
  outputs <- list()
  for (i in seq_along(df_list)){
    df_name   <- str_extract(names(df_list)[[i]], "[a-zA-Z0-9]+")
    full_name <- names(df_list)[[i]]
    print(paste("Processing:", full_name))

    if (is.null(df_test_list)){
      df <- df_list[[i]]
      index <- indices[[df_name]]
      df_test  <- datasets[[df_name]][index, ]
      df_train <- df[-index, ]
    } else {
      df_train <- df_list[[i]]
      df_test  <- df_test_list[[df_name]]
    }

    print(dim(df_train)); print(dim(df_test))
    print(sum(is.na(df_train))); print(sum(is.na(df_test)))

    df_train <- data.frame(rename_col(df_train, "df.Output", "Output"))

    # failed runs write a full-length row (7 fields) so the CSV stays rectangular
    ml_type    <- if (is.factor(df_train$Output)) "classification" else "regression"
    output     <- paste(full_name, "-", "-", ml_type, "-", sep = "_")
    log_output <- paste(Sys.time(), full_name, "-", "-", ml_type, "-", sep = "_")

    if (sum(is.na(df_train)) != 0 || nrow(df_train) < MIN_TRAIN_ROWS){
      # keep "-" row

    } else if (is.factor(df_train$Output)){
      if (identical(levels(df_train$Output), levels(df_test$Output)) &&
          !any(table(df_train$Output) < 1)){
        tic <- Sys.time()
        res <- safe(ml_classification(df_train, df_test,
                                      method = default_model(model, TRUE)), full_name)
        if (!is.null(res)){
          result <- paste(unlist(res), collapse = "_")
          time <- difftime(Sys.time(), tic, units = "secs")[[1]]
          output     <- paste(full_name, result, "classification", round(time, 4), sep = "_")
          log_output <- paste(Sys.time(), full_name, result, "classification", round(time, 4), sep = "_")
        }
      }

    } else {
      tic <- Sys.time()
      res <- safe(ml_regression(df_train, df_test,
                                method = default_model(model, FALSE)), full_name)
      if (!is.null(res)){
        result <- paste(unlist(res), collapse = "_")
        time <- difftime(Sys.time(), tic, units = "secs")[[1]]
        output     <- paste(full_name, result, "regression", round(time, 4), sep = "_")
        log_output <- paste(Sys.time(), full_name, result, "regression", round(time, 4), sep = "_")
      }
    }

    print(output)
    output <- str_split(output, "_")
    outputs <- c(outputs, output)

    write.table(t(unlist(output)), paste(filename, "csv", sep = "."), sep = ",",
                quote = FALSE, row.names = FALSE, col.names = FALSE, append = TRUE)
    write.table(t(unlist(log_output)), "log.csv", sep = ",",
                quote = FALSE, row.names = FALSE, col.names = FALSE, append = TRUE)
  }
  return(outputs)
}

ml_classification <- function(train.data, test.data, method = "ranger") {
  cl <- start_cluster()
  on.exit(stopCluster(cl))
  print(paste("Model:", method, "| cores:", getDoParWorkers()))

  fit <- caret::train(
    y = train.data$Output,
    x = dplyr::select(train.data, -c(Output)),
    method = method,
    preProcess = pre_proc(method),
    tuneLength = TUNE_LEN,
    trControl = caret::trainControl("cv", number = CV_FOLDS, allowParallel = TRUE),
    num.threads = 1
  )

  predTest <- predict(fit, test.data[, setdiff(names(train.data), "Output"), drop = FALSE])
  if (anyNA(predTest)) stop("NA predictions returned by the model")

  acc   <- mean(predTest == test.data$Output)
  res.k <- psych::cohen.kappa(data.frame(predTest, test.data$Output))$kappa

  print(paste(acc, res.k))
  return(list(res1 = acc, res2 = res.k))
}

ml_regression <- function(train.data, test.data, method = "ranger"){
  n <- names(train.data)
  f <- as.formula(paste("Output ~", paste(n[!n %in% "Output"], collapse = " + ")))

  cl <- start_cluster()
  on.exit(stopCluster(cl))
  print(paste("Model:", method, "| cores:", getDoParWorkers()))

  fit <- caret::train(
    f, data = train.data, method = method,
    preProcess = pre_proc(method),
    tuneLength = TUNE_LEN,
    trControl = caret::trainControl("cv", number = CV_FOLDS, allowParallel = TRUE),
    num.threads = 1
  )

  predictions <- predict(fit, test.data)
  rmse <- caret::RMSE(predictions, test.data$Output)
  r2   <- caret::R2(predictions, test.data$Output)
  return(list(res1 = rmse, res2 = r2))
}

ensemble_ml <- function(df_list, test_dfs, filename, model = NULL){
  for (i in seq_along(df_list)){
    df_name   <- str_extract(names(df_list)[[i]], "[a-zA-Z0-9]+")
    full_name <- names(df_list)[[i]]
    print(paste(full_name, " processing...", sep = ""))
    imp <- df_list[[i]]

    df <- mice::complete(imp, 1)
    df <- rename_col(df, "df.Output", "Output")
    classification <- is.factor(df$Output)
    method <- default_model(model, classification)
    df_test <- test_dfs[[df_name]]

    predictions <- list(); predictions_reg <- list()
    tic <- Sys.time()
    failed <- FALSE
    # MI file layout: dataset_mech_prop_metric1_metric2_time_type
    output     <- paste(full_name, "-", "-", "-", if (classification) "classification" else "regression", sep = "_")
    log_output <- paste(Sys.time(), output, sep = ",")

    for (j in 1:imp$m){
      df_train <- mice::complete(imp, j)
      df_train <- rename_col(df_train, "df.Output", "Output")

      if (sum(is.na(df_train)) != 0){
        failed <- TRUE; break

      } else if (classification){
        if (!identical(levels(df_train$Output), levels(df_test$Output)) || any(table(df_train$Output) < 1)){
          failed <- TRUE; break
        }
        cl <- start_cluster()
        fit <- tryCatch(safe(caret::train(
          y = df_train$Output,
          x = dplyr::select(df_train, -c(Output)),
          method = method,
          preProcess = pre_proc(method),
          tuneLength = TUNE_LEN,
          trControl = caret::trainControl("cv", number = CV_FOLDS, allowParallel = TRUE),
          num.threads = 1
        ), full_name), finally = stopCluster(cl))
        if (is.null(fit)) { failed <- TRUE; break }
        pr <- predict(fit, df_test[, setdiff(names(df_train), "Output"), drop = FALSE])
        if (anyNA(pr)) stop("ENVIRONMENT ERROR (run stopped): NA predictions returned by the model", call. = FALSE)
        predictions[[j]] <- pr
        print(paste("Prediction", j, "done"))

      } else {
        n <- names(df_train)
        f <- as.formula(paste("Output ~", paste(n[!n %in% "Output"], collapse = " + ")))
        cl <- start_cluster()
        fit <- tryCatch(safe(caret::train(
          f, data = df_train, method = method,
          preProcess = pre_proc(method),
          tuneLength = TUNE_LEN,
          trControl = caret::trainControl("cv", number = CV_FOLDS, allowParallel = TRUE),
          num.threads = 1
        ), full_name), finally = stopCluster(cl))
        if (is.null(fit)) { failed <- TRUE; break }
        predictions_reg[[j]] <- predict(fit, df_test)
        print(paste("Prediction", j, "done"))
      }
    }

    if (failed) {
      print("Error: imputation, target-level mismatch or failed fit")

    } else if (classification){
      pred_df <- as.data.frame(matrix(unlist(lapply(predictions, as.character)),
                                      nrow = length(predictions[[1]])), stringsAsFactors = FALSE)
      ensemble_pred <- apply(pred_df, 1, function(r) names(which.max(table(r))))
      ensemble_pred <- factor(ensemble_pred, levels = levels(df_test$Output))

      accuracy <- mean(ensemble_pred == df_test$Output)
      kappa <- psych::cohen.kappa(data.frame(ensemble_pred, df_test$Output))$kappa
      time <- difftime(Sys.time(), tic, units = "secs")[[1]]
      output     <- paste(full_name, accuracy, kappa, round(time, 4), "classification", sep = "_")
      log_output <- paste(Sys.time(), full_name, accuracy, kappa, round(time, 4), "classification", sep = ",")
      print(paste("Classification:", accuracy, kappa, round(time, 4)))

    } else {
      pred_mat <- do.call(cbind, lapply(predictions_reg, as.numeric))
      ensemble_reg <- rowMeans(pred_mat)
      rmse <- caret::RMSE(ensemble_reg, df_test$Output)
      r2   <- caret::R2(ensemble_reg, df_test$Output)
      time <- difftime(Sys.time(), tic, units = "secs")[[1]]
      output     <- paste(full_name, rmse, r2, round(time, 4), "regression", sep = "_")
      log_output <- paste(Sys.time(), full_name, rmse, r2, round(time, 4), "regression", sep = ",")
      print(paste("Regression:", rmse, r2, round(time, 4)))
    }

    write.table(t(unlist(output)), paste(filename, "csv", sep = "."), sep = ", ",
                quote = FALSE, row.names = FALSE, col.names = FALSE, append = TRUE)
    write.table(t(unlist(log_output)), "log.csv", sep = ", ",
                quote = FALSE, row.names = FALSE, col.names = FALSE, append = TRUE)
  }
}
