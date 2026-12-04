# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import html
import logging
import re
from typing import List

import gradio as gr

from nemo_skills.inference.chat_interface.chat_service import AppContext

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Styling helpers
# ------------------------------------------------------------------
_CUSTOM_CSS = """
#input-row {align-items: center;}
#send-btn, #cancel-btn {
  width: 48px !important;
  height: 48px !important;
  min-width: 48px !important;
  padding: 0 !important;
  font-size: 24px !important;
  line-height: 24px !important;
}
#msg-box textarea {
  resize: vertical;
}
"""


def _format_output(text: str) -> str:
    """Format special tool_call blocks as code for nicer display."""
    if not text:
        return ""

    parts = re.split(r"(<tool_call>.*?</tool_call>|```output.*?```)", text, flags=re.DOTALL)
    processed: list[str] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("<tool_call>") and part.endswith("</tool_call>"):
            processed.append(f"```python{part[len('<tool_call>') : -len('</tool_call>')]}```")
        elif part.startswith("```output") and part.endswith("```"):
            processed.append(part)
        else:
            processed.append(html.escape(part))
    return "".join(processed)


class ChatUI:
    """Gradio front-end wired to an `AppContext`."""

    def __init__(self, ctx: AppContext):
        self.ctx = ctx
        # Flag toggled by the "Cancel generation" button to interrupt streaming.
        self.cancel_requested: bool = False
        self.turns_for_prompt: list[dict] = []
        # Track the current prompt config override (None means use default)
        self.prompt_config_override: str | None = None

        with gr.Blocks(title="AI Chat Interface", theme=gr.themes.Soft(), css=_CUSTOM_CSS) as self.demo:
            # chat panel needs to exist before server panel (server panel references it in outputs list)
            self._build_chat_panel()

        self.chat_group.visible = True

    def _get_current_prompt_config(self) -> str:
        """Get the current prompt config, either override or default."""
        if self.prompt_config_override:
            return self.prompt_config_override
        return self.ctx.cfg.base_prompt_config

    # ------------------------------------------------------------------
    # UI builders
    # ------------------------------------------------------------------
    def _build_chat_panel(self):
        with gr.Column(visible=False) as self.chat_group:
            gr.Markdown("## Chat")
            self.subtitle_md = gr.Markdown("")

            # Parameters panel
            with gr.Accordion("Parameters", open=False) as self.params_accordion:
                with gr.Row():
                    self.max_tokens = gr.Slider(50, 20000, value=4000, step=50, label="Max new tokens")
                    self.temperature = gr.Slider(0.0, 1.2, value=0.0, step=0.05, label="Temperature")
                self.prompt_config_tb = gr.Textbox(
                    value=self.ctx.cfg.base_prompt_config,
                    label="Prompt Config",
                    placeholder="e.g., generic/math",
                    info="Override prompt config for this session",
                )
                self.reset_params_btn = gr.Button("Reset to defaults", variant="secondary", size="sm")

            self.chatbot = gr.Chatbot(height=450, show_label=False, bubble_full_width=False)
            with gr.Row(elem_id="input-row", equal_height=True):
                self.msg_tb = gr.Textbox(
                    show_label=False, placeholder="Type your message...", lines=3, scale=8, elem_id="msg-box"
                )
                # Send (arrow) and Cancel (square) buttons mimic a typical chat UI.
                self.send_btn = gr.Button("➤", variant="primary", elem_id="send-btn", scale=0)
                # Square stop icon (■). Hidden until a generation is in progress.
                self.cancel_btn = gr.Button(
                    "■", variant="secondary", visible=False, interactive=False, elem_id="cancel-btn", scale=0
                )
            self.clear_btn = gr.Button("Clear chat")

            # Bind events
            self.prompt_config_tb.change(
                self.on_prompt_config_change,
                inputs=[self.prompt_config_tb],
                outputs=[],
            )
            self.reset_params_btn.click(
                self.on_reset_params,
                inputs=[],
                outputs=[self.max_tokens, self.temperature, self.prompt_config_tb],
            )
            self.send_btn.click(
                self.handle_chat_submit,
                inputs=[self.msg_tb, self.max_tokens, self.temperature],
                outputs=[self.chatbot, self.send_btn, self.cancel_btn],
            ).then(lambda: gr.update(value=""), None, [self.msg_tb])
            self.msg_tb.submit(
                self.handle_chat_submit,
                inputs=[self.msg_tb, self.max_tokens, self.temperature],
                outputs=[self.chatbot, self.send_btn, self.cancel_btn],
            ).then(lambda: gr.update(value=""), None, [self.msg_tb])
            self.clear_btn.click(self.on_clear_chat, None, [self.chatbot, self.msg_tb])
            # Bind cancel event – returns updates for both send and cancel buttons.
            self.cancel_btn.click(self.on_cancel, None, [self.send_btn, self.cancel_btn])

    # ------------------------------------------------------------------
    # Event callbacks
    # ------------------------------------------------------------------
    def on_prompt_config_change(self, prompt_config_value: str):
        """Handle prompt config override changes."""
        if prompt_config_value.strip():
            # Only set override if it's different from the current default
            default_config = self.ctx.cfg.base_prompt_config
            if prompt_config_value.strip() != default_config:
                self.prompt_config_override = prompt_config_value.strip()
                logger.info("Set prompt config override: %s", self.prompt_config_override)
            else:
                self.prompt_config_override = None
                logger.info("Cleared prompt config override (matches default)")
        else:
            self.prompt_config_override = None
            logger.info("Cleared prompt config override (empty field)")

    def on_cancel(self):
        """Callback for the *Cancel generation* button.

        Sets an instance flag that the streaming loop checks to stop early and
        immediately disables the button in the UI.
        """
        # Request cancellation – the running generator will notice soon.
        self.cancel_requested = True
        # Immediately swap buttons in UI.
        return (
            gr.update(visible=True, interactive=True),  # send button visible again
            gr.update(visible=False, interactive=False),  # cancel button hidden
        )

    def on_clear_chat(self):
        """Clear chat history both in UI and internal state."""
        self.turns_for_prompt = []
        logger.info("Clear chat: cleared conversation history")
        return None, ""

    def on_reset_params(self):
        """Reset all parameters in the accordion to their default values."""
        self.prompt_config_override = None

        default_max_tokens = 4000
        default_temperature = 0.0
        default_prompt = self.ctx.cfg.base_prompt_config

        logger.info(
            "Reset params: max_tokens=%s, temp=%s, prompt=%s",
            default_max_tokens,
            default_temperature,
            default_prompt,
        )

        return (
            gr.update(value=default_max_tokens),  # max_tokens
            gr.update(value=default_temperature),  # temperature
            gr.update(value=default_prompt),  # prompt_config_tb
        )

    def handle_chat_submit(self, user_msg: str, max_tokens: int, temperature: float):
        if not user_msg.strip():
            yield (
                [(user_msg, "Please enter a question.")],
                gr.update(visible=True, interactive=True),
                gr.update(visible=False, interactive=False),
            )
            return

        # Reset cancellation flag and enable the button for this generation.
        self.cancel_requested = False

        if not self.ctx.cfg.support_multiturn:
            # if not multiturn, clear history
            self.turns_for_prompt = []

        chat_key = self.ctx.cfg.chat_input_key
        # Prepare the current user turn
        current_turn: dict = {chat_key: user_msg}

        self.turns_for_prompt.append(current_turn)

        # Initial UI update – show user question with empty assistant bubble.
        display_history: List[tuple[str, str]] = [
            (t[chat_key], _format_output(t.get("assistant", ""))) for t in self.turns_for_prompt
        ]

        bot_response_so_far = ""
        yield (
            display_history,
            gr.update(visible=False, interactive=False),  # hide send
            gr.update(visible=True, interactive=True),  # show cancel
        )

        try:
            stream = self.ctx.chat.stream_chat(
                self.turns_for_prompt,
                max_tokens,
                temperature,
                prompt_config_override=self._get_current_prompt_config(),
            )
            for chunk in stream:
                if self.cancel_requested:
                    break
                bot_response_so_far += chunk

                # safety check, should not happen
                if not display_history:
                    display_history = [(user_msg, "")]

                display_history[-1] = (user_msg, _format_output(bot_response_so_far))

                yield (
                    display_history,
                    gr.update(visible=False),
                    gr.update(),
                )

            # Finalise assistant response for this turn and update history display.
            current_turn["assistant"] = bot_response_so_far
            if display_history:
                display_history[-1] = (user_msg, _format_output(bot_response_so_far))

            yield (
                display_history,
                gr.update(visible=True, interactive=True),  # show send again
                gr.update(visible=False, interactive=False),  # hide cancel
            )
        except Exception as e:
            # On error reset last turn to avoid broken history.
            if self.turns_for_prompt and self.turns_for_prompt[-1] is current_turn:
                self.turns_for_prompt.pop()

            logger.exception("Chat failed")

            yield (
                [(user_msg, f"Error: {e}")],
                gr.update(visible=True, interactive=True),
                gr.update(visible=False, interactive=False),
            )

    def launch(self):
        return self.demo
