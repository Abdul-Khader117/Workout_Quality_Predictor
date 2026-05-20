"""
Utility functions for the workout quality prediction project.
Includes functions for saving/loading objects, file operations, etc.
"""
import os
import sys
import dill
import pickle
import numpy as np
import torch

from src.exception import CustomException
from src.logger import logging


def save_object(file_path: str, obj: object):
    """
    Save a Python object to a file using dill serialization.
    
    Args:
        file_path: Path where the object should be saved
        obj: Object to save
    
    Raises:
        CustomException: If saving fails
    """
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        
        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)
        
        logging.info(f"Object saved successfully to {file_path}")
    
    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path: str) -> object:
    """
    Load a Python object from a file using dill deserialization.
    
    Args:
        file_path: Path to the saved object file
    
    Returns:
        The loaded object
    
    Raises:
        CustomException: If loading fails
    """
    try:
        with open(file_path, "rb") as file_obj:
            obj = dill.load(file_obj)
        
        logging.info(f"Object loaded successfully from {file_path}")
        return obj
    
    except Exception as e:
        raise CustomException(e, sys)


def save_model(model, file_path: str, metadata: dict = None):
    """
    Save a PyTorch model with optional metadata.
    
    Args:
        model: PyTorch model to save
        file_path: Path where the model should be saved
        metadata: Optional dictionary with additional metadata
    
    Raises:
        CustomException: If saving fails
    """
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': model.state_dict(),
        }
        
        if metadata:
            checkpoint.update(metadata)
        
        torch.save(checkpoint, file_path)
        logging.info(f"Model saved successfully to {file_path}")
    
    except Exception as e:
        raise CustomException(e, sys)


def load_model(model, file_path: str, device='cpu'):
    """
    Load a PyTorch model from a checkpoint file.
    
    Args:
        model: PyTorch model instance to load weights into
        file_path: Path to the saved model checkpoint
        device: Device to load the model on ('cpu' or 'cuda')
    
    Returns:
        tuple: (loaded_model, metadata_dict)
    
    Raises:
        CustomException: If loading fails
    """
    try:
        checkpoint = torch.load(file_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Extract metadata (everything except model state)
        metadata = {k: v for k, v in checkpoint.items() if k != 'model_state_dict'}
        
        logging.info(f"Model loaded successfully from {file_path}")
        return model, metadata
    
    except Exception as e:
        raise CustomException(e, sys)


def ensure_dir(directory: str):
    """
    Ensure a directory exists, create if it doesn't.
    
    Args:
        directory: Directory path to ensure exists
    """
    try:
        os.makedirs(directory, exist_ok=True)
        logging.info(f"Directory ensured: {directory}")
    except Exception as e:
        raise CustomException(e, sys)
