"""
Custom exception handling for the workout quality prediction project.
Provides detailed error messages with file, line number, and error details.
"""
import sys
from src.logger import logging


def error_msg_details(error, error_detail):
    """
    Extract detailed error information including filename and line number.
    
    Args:
        error: The error message
        error_detail: sys module for extracting traceback
    
    Returns:
        str: Formatted error message with file, line, and error details
    """
    _, _, traceback = error_detail.exc_info()
    filename = traceback.tb_frame.f_code.co_filename
    error_message = "Error occurred in python script name [{0}] line number [{1}] error message [{2}]".format(
        filename, traceback.tb_lineno, str(error)
    )
    return error_message


class CustomException(Exception):
    """
    Custom exception class that logs detailed error information.
    """
    def __init__(self, error_message, error_detail):
        super().__init__(error_message)
        self.error_message = error_msg_details(error=error_message, error_detail=error_detail)
        logging.error(self.error_message)
    
    def __str__(self):
        return self.error_message
