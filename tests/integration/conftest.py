import pytest

from pyspark_joins_and_skew import data
from pyspark_joins_and_skew.env import stack_env
from pyspark_joins_and_skew.spark import session


@pytest.fixture(scope="session")
def spark():
    s = session(stack_env())
    data.register(s)
    return s
