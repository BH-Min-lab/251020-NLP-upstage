"""
Solar Pro 2 API 클라이언트 (간소화 버전)
토큰 사용량 최적화
"""

import os
import time
from typing import List, Dict, Optional
from openai import OpenAI


class SolarClient:
    """Upstage Solar Pro 2 API 클라이언트"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.upstage.ai/v1",
        model: str = "solar-pro",
        max_retries: int = 3,
        timeout: int = 60
    ):
        self.api_key = api_key or os.getenv("UPSTAGE_API_KEY")
        if not self.api_key:
            raise ValueError("UPSTAGE_API_KEY가 설정되지 않았습니다.")

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=base_url
        )
        self.model = model
        self.max_retries = max_retries
        self.timeout = timeout

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
        **kwargs
    ) -> str:
        """
        Chat Completions API 호출

        Args:
            messages: 메시지 리스트
            temperature: 온도
            max_tokens: 최대 토큰 수
            **kwargs: 추가 파라미터

        Returns:
            생성된 텍스트
        """
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=self.timeout,
                    **kwargs
                )
                return response.choices[0].message.content.strip()

            except Exception as e:
                if attempt >= self.max_retries:
                    raise RuntimeError(f"API 호출 실패: {e}") from e

                wait_time = min(2 ** attempt, 10)
                time.sleep(wait_time)

        raise RuntimeError("API 호출 실패")
