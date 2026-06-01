from abc import ABC, abstractmethod


class Agent(ABC):
    @abstractmethod
    def act(self, state: dict, agent_id: int) -> float:
        ...
