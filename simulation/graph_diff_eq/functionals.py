from functools import reduce
import numpy as np
from itertools import repeat
from types import FunctionType


def add_functions(f, g, time_elapsed=None):
    # if time_elapsed is not None:
    #    return lambda x, time_elapsed: f(x = x, time_elapsed = time_elapsed) + g(x = x, time_elapsed = time_elapsed)
    # else:
    #    return lambda x: f(x = x) + g(x = x)
    return lambda x, time_elapsed: (
        f(x=x, time_elapsed=time_elapsed) + g(x=x, time_elapsed=time_elapsed)
    )


def add_functions_1d(f, g):
    return lambda x: f(x=x) + g(x=x)


def add_multiple_functions(funcs):
    return reduce(add_functions, funcs)


def scalar_times_function(c, func):
    return lambda *a, **kw: c * func(*a, **kw)


add_functions_vectors = np.vectorize(add_functions)
add_1d_functions_vectors = np.vectorize(add_functions_1d)


def scalar_vector_times_function_elementwise(c_array, functions):
    return np.array(list(map(scalar_times_function, c_array, functions)))


def scalar_vector_times_function_dot_product_1d(c_array, functions):
    return reduce(
        add_functions_1d,
        list(scalar_vector_times_function_elementwise(c_array, functions)),
    )


def scalar_vector_times_function_dot_product(c_array, functions):
    return reduce(
        add_functions,
        list(scalar_vector_times_function_elementwise(c_array, functions)),
    )


def scalar_valued_matrix_times_function_product(c_matrix, functions):
    return np.array(
        list(
            map(
                scalar_vector_times_function_dot_product,
                [c for c in c_matrix],
                iter(repeat(functions)),
            )
        )
    )  # iter(np.tile( (functions), len(c_matrix))))))


def scalar_valued_matrix_times_function_product_1d(c_matrix, functions):
    return np.array(
        list(
            map(
                scalar_vector_times_function_dot_product_1d,
                [c for c in c_matrix],
                iter(repeat(functions)),
            )
        )
    )


def shift_function_vector(shift_functional, function_vector, edge_lengths, velocity):
    return np.array(
        list(map(shift_functional, function_vector, repeat(velocity), edge_lengths))
    )


## not really a functional:
def eval_parallel(functions, x, time_elapsed=None, edge_lengths_for_scaling=None):
    if edge_lengths_for_scaling is not None:
        x = (
            np.tile(x, [functions.shape[0], 1])
            * edge_lengths_for_scaling[:, np.newaxis]
        )
        if time_elapsed is None:
            return np.array(list(map(FunctionType.__call__, functions, x)))
        else:
            return np.array(
                list(map(FunctionType.__call__, functions, x, repeat(time_elapsed)))
            )
    else:
        # for initial edge function evaluation without time variable
        if time_elapsed is None:
            return np.array(list(map(FunctionType.__call__, functions, repeat(x))))
        else:
            return np.array(
                list(
                    map(
                        FunctionType.__call__,
                        functions,
                        repeat(x),
                        repeat(time_elapsed),
                    )
                )
            )


def eval_parallel_equidistant_according_to_edge_length(functions, x, time_elapsed):

    return np.array(
        list(map(FunctionType.__call__, functions, repeat(x), repeat(time_elapsed)))
    )
