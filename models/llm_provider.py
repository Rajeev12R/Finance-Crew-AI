"""
Hugging Face LLM Provider - Free models for the agent crew
"""
from typing import Optional
import os
from langchain_community.llms import HuggingFaceHub
from langchain_community.llms import HuggingFaceEndpoint
from langchain.callbacks.manager import CallbackManager
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from rich.console import Console

console = Console()


class LLMProvider:
    """
    Provides LLM instances using free Hugging Face models
    """

    # Recommended free models for financial analysis
    RECOMMENDED_MODELS = {
        "zephyr": {
            "id": "HuggingFaceH4/zephyr-7b-beta",
            "description": "Great for instruction following and analysis"
        },
        "mistral": {
            "id": "mistralai/Mistral-7B-Instruct-v0.2",
            "description": "Excellent reasoning capabilities"
        },
        "phi2": {
            "id": "microsoft/phi-2",
            "description": "Compact but powerful"
        },
        "falcon": {
            "id": "tiiuae/falcon-7b-instruct",
            "description": "Good for structured outputs"
        },
        "llama2": {
            "id": "meta-llama/Llama-2-7b-chat-hf",
            "description": "Meta's powerful open model"
        }
    }

    def __init__(
            self,
            model_name: str = "zephyr",
            huggingface_token: Optional[str] = None,
            temperature: float = 0.7,
            max_tokens: int = 2048,
            streaming: bool = False
    ):
        self.model_name = model_name
        self.token = huggingface_token or os.getenv("HUGGINGFACE_API_TOKEN")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.streaming = streaming

        if not self.token:
            console.print(
                "[yellow]⚠️ No HuggingFace token found. "
                "Set HUGGINGFACE_API_TOKEN environment variable.[/yellow]"
            )
            console.print(
                "[cyan]Get your free token at: https://huggingface.co/settings/tokens[/cyan]"
            )

    def get_model_id(self) -> str:
        """Get the full model ID from short name"""
        if self.model_name in self.RECOMMENDED_MODELS:
            return self.RECOMMENDED_MODELS[self.model_name]["id"]
        return self.model_name

    def get_llm(self):
        """
        Get a LangChain-compatible LLM instance
        """
        model_id = self.get_model_id()

        console.print(f"[green]🤖 Loading model: {model_id}[/green]")

        callbacks = None
        if self.streaming:
            callbacks = CallbackManager([StreamingStdOutCallbackHandler()])

        try:
            # Using HuggingFaceEndpoint (recommended for API calls)
            llm = HuggingFaceEndpoint(
                repo_id=model_id,
                huggingfacehub_api_token=self.token,
                temperature=self.temperature,
                max_new_tokens=self.max_tokens,
                callbacks=callbacks,
                task="text-generation"
            )

            console.print("[green]✅ Model loaded successfully![/green]")
            return llm

        except Exception as e:
            console.print(f"[red]❌ Error loading model: {e}[/red]")
            console.print("[yellow]Falling back to HuggingFaceHub...[/yellow]")

            # Fallback to HuggingFaceHub
            llm = HuggingFaceHub(
                repo_id=model_id,
                huggingfacehub_api_token=self.token,
                model_kwargs={
                    "temperature": self.temperature,
                    "max_new_tokens": self.max_tokens
                }
            )
            return llm

    @classmethod
    def list_models(cls):
        """List all recommended models"""
        console.print("\n[bold cyan]📋 Available Free Models:[/bold cyan]\n")
        for name, info in cls.RECOMMENDED_MODELS.items():
            console.print(f"  [green]{name}[/green]: {info['id']}")
            console.print(f"    └─ {info['description']}\n")


class LocalLLMProvider:
    """
    For running models locally (requires more RAM/GPU)
    """

    def __init__(
            self,
            model_name: str = "microsoft/phi-2",
            device: str = "auto"
    ):
        self.model_name = model_name
        self.device = device

    def get_llm(self):
        """Load model locally using transformers"""
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
        from langchain_community.llms import HuggingFacePipeline

        console.print(f"[green]🤖 Loading local model: {self.model_name}[/green]")
        console.print("[yellow]This may take a while and requires significant RAM...[/yellow]")

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map=self.device,
            torch_dtype="auto",
            trust_remote_code=True
        )

        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=1024,
            temperature=0.7,
            do_sample=True
        )

        llm = HuggingFacePipeline(pipeline=pipe)
        console.print("[green]✅ Local model loaded![/green]")

        return llm