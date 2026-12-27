class GwenflowException(Exception):  # noqa: N818
    """Base class for all exceptions in Gwenflow."""


class MaxTurnsExceeded(GwenflowException):
    """Exception raised when the maximum number of turns is exceeded."""

    message: str

    def __init__(self, message: str):
        self.message = message


class ModelBehaviorError(GwenflowException):
    """Exception raised when the model does something unexpected."""

    message: str

    def __init__(self, message: str):
        self.message = message


class UserError(GwenflowException):
    """Exception raised when the user makes an error."""

    message: str

    def __init__(self, message: str):
        self.message = message


class BackgroundResponseTimeoutError(GwenflowException, TimeoutError):
    message: str

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class ModelRetry(GwenflowException):  # noqa: N818
    """Raised by an output validator, or by a tool, to send the model back to work.

    The message is what the model reads: say what is wrong and what to do
    instead. From an output validator, the answer is refused and the message
    is sent as a correction request; from a tool, the message is the result
    of the tool call.
    """

    message: str

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message
