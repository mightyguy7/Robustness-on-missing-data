library(caret)
library(e1071)
library(rpart)
library(dplyr)
library(stringr)


ml_all <- function(df_list, indices = NULL, filename, df_test_list = NULL) {
  outputs <- list()

  for (i in 1:length(df_list)) {
    df_name <- str_extract(names(df_list)[[i]], "[a-zA-Z0-9]+")
    print("Name:")
    print(df_name)
    print(names(df_list)[[i]])
    full_name <- names(df_list)[[i]]

    if (is.null(df_test_list)) {
      df <- df_list[[i]]
      index <- indices[[df_name]]
      df_test <- datasets[[df_name]][index, ]
      df_train <- df[-index, ]
    } else {
      df_train <- df_list[[i]]
      df_test <- df_test_list[[df_name]]
    }

    df_train <- data.frame(rename_col(df_train, "df.Output", "Output"))

    if (sum(is.na(df_train)) != 0 || nrow(df_train) == 0) {
      output <- paste(full_name, "-", "-", sep = "_")
      log_output <- paste(full_name, "-", "-", sep = "_")
    } else if (is.factor(df_train$Output)) {
      if (!identical(levels(df_train$Output), levels(df_test$Output)) || any(table(df_train$Output) < 1)) {
        output <- paste(full_name, "-", "-", sep = "_")
        log_output <- paste(paste(Sys.time()), full_name, "-", "-", "classification", 0, sep = "_")
      } else {
        tic <- Sys.time()
        result <- tryCatch(
          paste(unlist(ml_classification(df_train, df_test)), collapse = "_"),
          error = function(e) {
            message("Classification failed on ", full_name, ": ", conditionMessage(e))
            "-_-"
          }
        )
        time <- difftime(Sys.time(), tic, units = "secs")[[1]]
        output <- paste(full_name, result, "classification", round(time, 4), sep = "_")
        log_output <- paste(paste(Sys.time()), full_name, result, "classification", round(time, 4), sep = "_")
      }
    } else {
      tic <- Sys.time()
      result <- tryCatch(
        paste(unlist(ml_regression(df_train, df_test)), collapse = "_"),
        error = function(e) {
          message("Regression failed on ", full_name, ": ", conditionMessage(e))
          "-_-"
        }
      )
      time <- difftime(Sys.time(), tic, units = "secs")[[1]]
      output <- paste(full_name, result, "regression", round(time, 4), sep = "_")
      log_output <- paste(paste(Sys.time()), full_name, result, "regression", round(time, 4), sep = "_")
    }

    print(output)
    output <- str_split(output, "_")
    outputs <- c(outputs, output)

    write.table(t(unlist(output)), paste(filename, "csv", sep = "."), sep = ",", quote = FALSE, row.names = FALSE, col.names = FALSE, append = TRUE)
    write.table(t(unlist(log_output)), "log.csv", sep = ",", quote = FALSE, row.names = FALSE, col.names = FALSE, append = TRUE)
  }

  return(outputs)
}


ml_classification <- function(train.data, test.data) {
  library(caret)
  library(psych)
  library(rpart)
  library(doParallel)

  train_method <- "rpart"

  n_cores <- detectCores()
  cl <- makeCluster(max(1, n_cores %/% 2))
  registerDoParallel(cl)
  on.exit(try(stopCluster(cl), silent = TRUE), add = TRUE)
  print(paste("Number of cores in use:", getDoParWorkers(), sep = " "))

  fit <- train(
    y = train.data$Output,
    x = select(train.data, -c(Output)),
    method = train_method,
    tuneLength = 5,
    trControl = trainControl("cv", number = 10, allowParallel = TRUE)
  )

  predTest <- predict(fit, test.data)
  acc <- mean(predTest == test.data$Output)
  res.k <- cohen.kappa(data.frame(predTest, test.data$Output))$kappa

  print(paste(acc, res.k))
  return(list(res1 = acc, res2 = res.k))
}


ml_regression <- function(train.data, test.data) {
  library(rpart)
  library(doParallel)

  train_method <- "rpart"
  n <- names(train.data)
  f <- as.formula(paste("Output ~", paste(n[!n %in% "Output"], collapse = " + ")))

  n_cores <- detectCores()
  cl <- makeCluster(max(1, n_cores %/% 2))
  registerDoParallel(cl)
  on.exit(try(stopCluster(cl), silent = TRUE), add = TRUE)
  print(paste("Number of cores in use:", getDoParWorkers(), sep = " "))

  fit <- train(
    f, data = train.data, method = train_method,
    preProcess = c("center", "scale"),
    tuneLength = 5,
    trControl = trainControl("cv", number = 10, allowParallel = TRUE)
  )

  predictions <- fit %>% predict(test.data)
  rmse <- RMSE(predictions, test.data$Output)
  r2 <- R2(predictions, test.data$Output)

  return(list(res1 = rmse, res2 = r2))
}


ensemble_ml <- function(df_list, test_dfs, filename) {
  library(mice)
  library(caret)
  library(psych)
  library(rpart)
  library(doParallel)

  train_method <- "rpart"

  for (i in 1:length(df_list)) {
    df_name <- str_extract(names(df_list)[[i]], "[a-z]+")
    full_name <- names(df_list)[[i]]
    print(paste(full_name, " processing...", sep = ""))
    imp <- df_list[[i]]

    df <- complete(imp, 1)
    df <- rename_col(df, "df.Output", "Output")
    classification <- is.factor(df$Output)

    df_test <- test_dfs[[df_name]]

    predictions <- list()
    predictions_reg <- {}
    tic <- Sys.time()
    failed <- FALSE

    for (j in 1:imp$m) {
      df_train <- complete(imp, j)
      df_train <- rename_col(df_train, "df.Output", "Output")

      if (sum(is.na(df_train)) != 0) {
        message("Remaining NAs in ", full_name, " (m=", j, "): ", sum(is.na(df_train)))
        failed <- TRUE
        output <- paste(full_name, "-", "-", sep = "_")
        log_output <- paste(full_name, "-", "-", sep = "_")
        break
      } else if (classification) {
        if (!identical(levels(df_train$Output), levels(df_test$Output)) || any(table(df_train$Output) < 1)) {
          message("Missing class levels in ", full_name, " (m=", j, ")")
          output <- paste(full_name, "-", "-", sep = "_")
          log_output <- paste(full_name, "-", "-", sep = "_")
          failed <- TRUE
          break
        } else {
          n_cores <- detectCores()
          cl <- makeCluster(max(1, n_cores %/% 2))
          registerDoParallel(cl)
          print(paste("Number of cores in use:", getDoParWorkers(), sep = " "))

          fit <- tryCatch({
            train(
              y = df_train$Output,
              x = select(df_train, -c(Output)),
              method = train_method,
              tuneLength = 5,
              trControl = trainControl("cv", number = 10, allowParallel = TRUE)
            )
          }, error = function(e) {
            message("Ensemble classification failed on ", full_name, " (m=", j, "): ", conditionMessage(e))
            NULL
          }, finally = {
            try(stopCluster(cl), silent = TRUE)
          })

          if (is.null(fit)) {
            output <- paste(full_name, "-", "-", sep = "_")
            log_output <- paste(full_name, "-", "-", sep = "_")
            failed <- TRUE
            break
          }

          # Store as character so matrix() does not convert factor levels to integers
          predictions[[j]] <- as.character(predict(fit, df_test))
          print(paste("Prediction ", j, ": ", sep = ""))
        }
      } else {
        n <- names(df_train)
        f <- as.formula(paste("Output ~", paste(n[!n %in% "Output"], collapse = " + ")))

        n_cores <- detectCores()
        cl <- makeCluster(max(1, n_cores %/% 2))
        registerDoParallel(cl)
        print(paste("Number of cores in use:", getDoParWorkers(), sep = " "))

        fit <- tryCatch({
          train(
            f, data = df_train, method = train_method,
            preProcess = c("center", "scale"),
            trControl = trainControl("cv", number = 10, allowParallel = TRUE),
            tuneLength = 5
          )
        }, error = function(e) {
          message("Ensemble regression failed on ", full_name, " (m=", j, "): ", conditionMessage(e))
          NULL
        }, finally = {
          try(stopCluster(cl), silent = TRUE)
        })

        if (is.null(fit)) {
          output <- paste(full_name, "-", "-", sep = "_")
          log_output <- paste(full_name, "-", "-", sep = "_")
          failed <- TRUE
          break
        }

        predictions_reg[[j]] <- fit %>% predict(df_test)
      }
    }

    if (failed) {
      print(paste("Skipping/logging failed dataset:", full_name))
    } else if (classification) {
      pred_mat <- do.call(cbind, predictions)
      ensemble_pred <- apply(pred_mat, 1, function(row) {
        tt <- table(row)
        names(tt)[which.max(tt)]
      })
      # Force the exact factor levels of df_test$Output even if a rare class was never predicted
      ensemble_pred <- factor(ensemble_pred, levels = levels(df_test$Output))

      accuracy <- mean(ensemble_pred == df_test$Output)
      kappa <- cohen.kappa(data.frame(ensemble_pred, df_test$Output))$kappa
      time <- difftime(Sys.time(), tic, units = "secs")[[1]]
      output <- paste(full_name, accuracy, kappa, round(time, 4), "classification", sep = "_")
      log_output <- paste(paste(Sys.time()), full_name, accuracy, kappa, round(time, 4), "classification", sep = ",")
      print(paste("Classification:", accuracy, kappa, round(time, 4), sep = " "))
    } else {
      predictions_reg <- as.data.frame(matrix(unlist(predictions_reg), nrow = length(unlist(predictions_reg[1]))))
      ensemble_reg <- {}
      for (k in 1:nrow(predictions_reg)) {
        ensemble_reg[[k]] <- mean(as.matrix(predictions_reg[k, ]))
      }
      ensemble_reg <- as.numeric(unlist(ensemble_reg))
      rmse <- RMSE(ensemble_reg, df_test$Output)
      r2 <- R2(ensemble_reg, df_test$Output)

      time <- difftime(Sys.time(), tic, units = "secs")[[1]]
      print(paste("Regression:", rmse, r2, round(time, 4), sep = " "))
      output <- paste(full_name, rmse, r2, round(time, 4), "regression", sep = "_")
      log_output <- paste(paste(Sys.time()), full_name, rmse, r2, round(time, 4), "regression", sep = ",")
    }
    write.table(t(unlist(output)), paste(filename, "csv", sep = "."), sep = ", ", quote = FALSE, row.names = FALSE, col.names = FALSE, append = TRUE)
    write.table(t(unlist(log_output)), "log.csv", sep = ", ", quote = FALSE, row.names = FALSE, col.names = FALSE, append = TRUE)
  }
}