from typing import Any, List, Optional, Union

import numpy as np
import keras
from keras.layers import ELU, LeakyReLU, ReLU, Activation
from keras.losses import Loss, MeanSquaredError as MSE_Loss  # keras 3 renames
from keras.metrics import MeanSquaredError, RootMeanSquaredError
from keras.optimizers import SGD, Adam  # no more .legacy submodule
import keras.ops as ops

def get_activation(name: str) -> Optional[Union[LeakyReLU, ReLU, ELU]]:
    """Returns keras activation object based on provided name (String)

    Parameters:
    name: str
        name of activation function (supported functions are 'leakyrelu', 'relu', 'elu', 'linear')

    Returns:
    activation: Optional[Union[LeakyReLU, ReLU, ELU]]
        corresponding Activation
    """
    if name == "softplus":
        return Activation("softplus")
    
    if name == "leakyrelu":
        return LeakyReLU()
    if name == "relu":
        return ReLU()
    if name == "elu":
        return ELU()
    if name == "linear":
        return None
    raise ValueError(name, ": no valid activation name")


def get_optimizer(name: str, learning_rate: float) -> Union[SGD, Adam]:
    """Returns keras optimizer object based on provided name (String)

    Parameters:
    name: str
        name of optimizer (supported functions are 'SGD', 'Adam')

    Returns:
    Optimizer: Union[SGD, Adam]
        corresponding Optimizer
    """

    if name == "SGD":
        return SGD(learning_rate=learning_rate)
    if name == "Adam":
        return Adam(learning_rate=learning_rate, clipnorm=1.0)
    raise ValueError(name, ": no valid loss function name")


def get_loss_function(name: str) -> MSE_Loss:
    """Returns keras loss function based on provided name (String)

    Parameters:
    name: str
        name of loss function (metric) (supported functions is 'MSE')

    Returns:
    loss function: MSE
        corresponding tensorflow.keras.losses object
    """

    if name == "MSE":
        return MSE_Loss()

    if name == "Custom_MSE":
        return CustomMSE()

    raise ValueError(name, ": no valid loss function name")

class MaskedMSE(Loss):
    def __init__(self, mask, name="masked_mse"):
        super().__init__(name=name)
        # mask shape: (nr_rows, nr_cols)
        self.mask = ops.convert_to_tensor(mask, dtype="float32")

    def call(self, y_true, y_pred):
        sq_err = ops.square(y_true - y_pred) * self.mask
        # Average only over the active training cells
        return ops.sum(sq_err) / (ops.sum(self.mask) * ops.cast(ops.shape(y_true)[0], "float32") + 1e-8)


class MaskedWAPE(Loss):
    def __init__(self, mask, epsilon=1.0, name="masked_wape"):
        super().__init__(name=name)
        self.mask = ops.convert_to_tensor(mask, dtype="float32")
        self.epsilon = epsilon

    def call(self, y_true, y_pred):
        # Broadcast mask over batch dimension
        abs_err = ops.abs(y_true - y_pred) * self.mask
        abs_actual = ops.abs(y_true) * self.mask
        # Compute Weighted Absolute Percentage Error across training cells
        return ops.sum(abs_err) / (ops.sum(abs_actual) + self.epsilon)

class CustomMSE(Loss):
    def __init__(self):
        super().__init__()

    def call(self, y_true, y_pred):
        return ops.mean(ops.multiply(ops.square(y_pred - y_true), ops.square(y_true + 1)), axis=-1)


def get_metrics(*names) -> List[Union[MeanSquaredError, RootMeanSquaredError]]:
    """Returns metrics on provided names (Strings)

    Parameters:
    names: Tuple[str]
        name of metrics (supported metrics is 'MSE', 'RMSE')

    Returns:
    list of metrics: List[Union[MeanSquaredError, RootMeanSquaredError]]
        corresponding list of tensorflow.keras.losses / tf.keras.metrics objects
    """

    metrics = []
    for name in names:
        if name == "MSE":
            metrics.append(MeanSquaredError())
        elif name == "RMSE":
            metrics.append(RootMeanSquaredError())
        else:
            raise ValueError(name, ": no valid metric name")
    return metrics


def flatten_nested_list(nested_list: List[Any]) -> List[Any]:
    """Flattens nestes list ([[1,2,3,4],[[5,6],[7,8]]] -> [1,2,3,4,5,6,7,8])

    Paramters:
    nested_list: List[Any]
        Nested list to be flattened

    Returns:
    flattened_list: List[Any]
        Flattened list
    """
    flattened_list = []
    for l in nested_list:
        if isinstance(l, list):
            flattened_list.extend(flatten_nested_list(l))
        else:
            flattened_list.append(l)
    return flattened_list
