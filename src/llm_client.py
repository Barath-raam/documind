"""Unified LLM client supporting OpenAI, OpenAI-compatible endpoints, and Google Gemini."""

from __future__ import annotations

from src.config import AppConfig


class LLMClientError(RuntimeError):
    """Raised when an LLM API call fails or credentials are missing."""


class LLMClient:
    """Unified wrapper for OpenAI and Gemini chat/completion APIs."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.provider = config.llm_provider

    @property
    def is_configured(self) -> bool:
        return self.config.has_valid_llm_credentials()

    @property
    def model_label(self) -> str:
        if self.provider == "gemini":
            return f"Gemini ({self.config.gemini_model})"
        return f"{self.provider.replace('_', ' ').title()} ({self.config.openai_model})"

    def chat(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> str:
        """Send a multi-turn chat request to the configured LLM provider."""
        if not self.is_configured:
            raise LLMClientError(
                f"API key for '{self.provider}' is not configured. "
                "Please add it in the sidebar Settings or in your .env file."
            )

        if self.provider == "gemini":
            return self._call_gemini(system_prompt, messages, temperature, json_mode)
        if self.provider in ("openai", "openai_compatible"):
            return self._call_openai(system_prompt, messages, temperature, json_mode)
        raise LLMClientError(f"Unsupported LLM provider: {self.provider}")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> str:
        """Convenience single-turn generation."""
        return self.chat(
            system_prompt=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            temperature=temperature,
            json_mode=json_mode,
        )

    def _call_openai(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        temperature: float,
        json_mode: bool,
    ) -> str:
        try:
            from openai import OpenAI

            kwargs: dict = {"api_key": self.config.openai_api_key}
            if self.config.openai_base_url:
                kwargs["base_url"] = self.config.openai_base_url
            client = OpenAI(**kwargs)

            full_messages = [{"role": "system", "content": system_prompt}, *messages]
            create_kwargs: dict = {
                "model": self.config.openai_model,
                "messages": full_messages,
                "temperature": temperature,
            }
            if json_mode:
                create_kwargs["response_format"] = {"type": "json_object"}

            response = client.chat.completions.create(**create_kwargs)
            content = response.choices[0].message.content or ""
            return content.strip()
        except Exception as exc:
            raise LLMClientError(f"OpenAI API error: {exc}") from exc

    def _call_gemini(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        temperature: float,
        json_mode: bool,
    ) -> str:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.config.gemini_api_key)

            # Format conversation history into Gemini contents
            contents: list[types.Content] = []
            for msg in messages:
                role = "model" if msg["role"] == "assistant" else "user"
                contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part.from_text(text=msg["content"])],
                    )
                )

            cfg_kwargs: dict = {
                "system_instruction": system_prompt,
                "temperature": temperature,
            }
            if json_mode:
                cfg_kwargs["response_mime_type"] = "application/json"

            response = client.models.generate_content(
                model=self.config.gemini_model,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            return (response.text or "").strip()
        except Exception as exc:
            raise LLMClientError(f"Gemini API error: {exc}") from exc
