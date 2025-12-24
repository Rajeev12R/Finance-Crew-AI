"""
Base Agent Class - Foundation for all agents
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from rich.console import Console
from rich.panel import Panel

console = Console()


@dataclass
class AgentResponse:
    """Standard response format for agents"""
    agent_name: str
    task: str
    result: Any
    status: str  # "success", "error", "partial"
    metadata: Dict[str, Any] = None

    def to_dict(self) -> Dict:
        return {
            "agent_name": self.agent_name,
            "task": self.task,
            "result": self.result,
            "status": self.status,
            "metadata": self.metadata or {}
        }


class BaseAgent(ABC):
    """
    Abstract base class for all agents in the crew
    """

    def __init__(
            self,
            name: str,
            role: str,
            goal: str,
            backstory: str,
            llm: Any = None,
            verbose: bool = True
    ):
        self.name = name
        self.role = role
        self.goal = goal
        self.backstory = backstory
        self.llm = llm
        self.verbose = verbose
        self.memory: List[Dict] = []

    def log(self, message: str, style: str = "cyan"):
        """Log agent activity"""
        if self.verbose:
            console.print(f"[{style}][{self.name}] {message}[/{style}]")

    def think(self, context: str) -> str:
        """
        Use LLM to generate thoughts/analysis
        """
        if not self.llm:
            return "No LLM available for thinking."

        prompt = f"""You are {self.name}, a {self.role}.
Your goal: {self.goal}
Background: {self.backstory}

Given the following context, provide your analysis:
{context}

Provide a detailed, professional response:"""

        try:
            response = self.llm.invoke(prompt)
            return response
        except Exception as e:
            self.log(f"Error in thinking: {e}", "red")
            return f"Error generating response: {e}"

    def add_to_memory(self, item: Dict):
        """Add item to agent's memory"""
        self.memory.append(item)

    def get_memory(self) -> List[Dict]:
        """Get agent's memory"""
        return self.memory

    def clear_memory(self):
        """Clear agent's memory"""
        self.memory = []

    def display_info(self):
        """Display agent information"""
        info = f"""
[bold]Name:[/bold] {self.name}
[bold]Role:[/bold] {self.role}
[bold]Goal:[/bold] {self.goal}
[bold]Backstory:[/bold] {self.backstory}
        """
        console.print(Panel(info, title=f"🤖 {self.name}", border_style="cyan"))

    @abstractmethod
    def execute(self, task: Dict[str, Any]) -> AgentResponse:
        """
        Execute the agent's main task
        Must be implemented by subclasses
        """
        pass