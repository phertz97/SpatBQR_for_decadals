######################################################################################
# Author: Philipp Ertz, March 2026
#
# Function wraps another function for error handling. If the execution of the wrapped
# function fails, up to 10 new attempts are made. Only wrap functions, that seem to
# fail randomly for safer execution.
######################################################################################

retry_wrapper <- function(fun, ..., max_attempts = 10, wait = 0) {
    had_failure <- FALSE

    for (attempt in seq_len(max_attempts)) {
        result <- tryCatch(
            fun(...),
            error = function(e) e
        )

        if (!inherits(result, "error")) {
            if (had_failure) {
                message(sprintf(
                    "Function succeeded on attempt %d after previous failure(s).",
                    attempt
                ))
            }
            return(result)
        }

        had_failure <- TRUE

        if (attempt == max_attempts) {
            stop(sprintf(
                "Function failed after %d attempts: %s",
                max_attempts,
                result$message
            ))
        }

        message(sprintf(
            "Attempt %d failed: %s",
            attempt,
            result$message
        ))

        if (wait > 0) Sys.sleep(wait)
    }
}
