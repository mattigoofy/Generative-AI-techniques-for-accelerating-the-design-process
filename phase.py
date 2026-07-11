from abc import ABC, abstractmethod


class Phase(ABC):
    def __init__(self, config: object, pipeline_data: dict):
        self.config = config
        self.pipeline_data = pipeline_data

    @abstractmethod
    def run(self) -> None:
        pass

    @abstractmethod
    def test(self) -> None:
        pass


