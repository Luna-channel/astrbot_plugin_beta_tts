from __future__ import annotations

import json
import random
import re
from typing import Any

import httpx

from astrbot.api import AstrBotConfig, llm_tool, logger
from astrbot.api.event import AstrMessageEvent, MessageChain, ResultContentType, filter
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star, register
from astrbot.core import file_token_service
from astrbot.core.message.components import Plain, Record

from .adapters import (
    PlatformPromptSpec,
    call_minimax_adapter,
    clean_target_language,
    get_minimax_spec,
    sanitize_text_for_spec,
)
from .prompts import build_optimizer_prompts

PLUGIN_VERSION = "1.2.1"
_FORCE_ORIGINAL_MARKER = "__original__"
_RESET_WORDS = frozenset({"reset", "clear", "inherit", "default", "重置", "清除", "默认", "继承"})
_SCOPE_SESSION_WORDS = frozenset({"here", "session", "window", "当前", "窗口", "本窗口", "单窗口", "本群"})
_SCOPE_PROFILE_WORDS = frozenset({"group", "profile", "分组", "所在组", "组"})
_SCOPE_GLOBAL_WORDS = frozenset({"all", "global", "全部", "全局"})


@register(
    "beta_tts",
    "柯尔",
    "小贝的智能语音优化（MiniMax专用）- 结合小模型决策与语音优化的智能 TTS 策略插件",
    PLUGIN_VERSION,
)
class BetaTTSPlugin(Star):
    """接管 AstrBot 语音发送策略（MiniMax 中转专用）。"""

    def __init__(self, context: Context, config: AstrBotConfig | None = None):
        super().__init__(context)
        self.config: AstrBotConfig | dict[str, Any] = (
            config if config is not None else {}
        )
        self._http_client: httpx.AsyncClient | None = None

    async def initialize(self) -> None:
        self._http_client = httpx.AsyncClient(timeout=60.0, follow_redirects=True)
        self._sync_profile_probabilities()
        logger.info(f"[BetaTTS] 小贝的智能语音优化（MiniMax专用）v{PLUGIN_VERSION} 已启动")

    @filter.on_astrbot_loaded()
    async def on_astrbot_loaded(self) -> None:
        self._sync_profile_probabilities()

    async def terminate(self) -> None:
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    # =========================================================================
    # 配置与分组概率管理
    # =========================================================================

    def _cfg(self, section: str, key: str, default: Any = None) -> Any:
        sec = self.config.get(section, {})
        if isinstance(sec, dict):
            return sec.get(key, default)
        return default

    def _is_debug(self) -> bool:
        return bool(self.config.get("debug_mode", False))

    def _is_prompt_log_enabled(self) -> bool:
        return bool(self.config.get("log_prompt_detail", False))

    def _is_optimizer_enabled(self) -> bool:
        return bool(self._cfg("llm_optimizer_settings", "enable_optimizer", True))

    def _get_profile_id_and_name(self, umo: str) -> tuple[str, str]:
        """解析会话 UMO 命中的 AstrBot 配置分组 (id, name)。"""
        try:
            info = self.context.astrbot_config_mgr.get_conf_info(umo)
            conf_id = str(info.get("id", "default"))
            conf_name = str(info.get("name", conf_id))
            return conf_id, conf_name
        except Exception:
            return "default", "default"

    def _get_all_astrbot_profiles(self) -> list[tuple[str, str, float | None]]:
        """返回 AstrBot 当前所有配置分组 [(id, name, native_tts_prob), ...]。"""
        profiles: list[tuple[str, str, float | None]] = []
        try:
            acm = self.context.astrbot_config_mgr
            confs = getattr(acm, "confs", {}) or {}
            abconf_data = getattr(acm, "abconf_data", None) or {}

            def _read_native_prob(cid: str) -> float | None:
                conf_obj = confs.get(cid)
                if conf_obj is None:
                    return None
                tts_cfg = conf_obj.get("provider_tts_settings", {})
                if isinstance(tts_cfg, dict) and "trigger_probability" in tts_cfg:
                    try:
                        return max(0.0, min(1.0, float(tts_cfg["trigger_probability"])))
                    except (TypeError, ValueError):
                        return None
                return None

            profiles.append(("default", "default", _read_native_prob("default")))
            for conf_id, meta in abconf_data.items():
                if isinstance(meta, dict):
                    name = str(meta.get("name") or conf_id).strip()
                    profiles.append((str(conf_id), name, _read_native_prob(str(conf_id))))
        except Exception as e:
            if self._is_debug():
                logger.warning(f"[BetaTTS] 读取 AstrBot 配置分组失败: {e}")
        return profiles or [("default", "default", None)]

    def _parse_profile_probabilities(self) -> dict[str, float]:
        """解析插件配置中的分组概率列表。"""
        raw_list = self._cfg("trigger_settings", "profile_probabilities", []) or []
        mapping: dict[str, float] = {}
        for item in raw_list:
            if not isinstance(item, str) or "|" not in item:
                continue
            name, raw_prob = item.split("|", 1)
            name = name.strip()
            if not name:
                continue
            try:
                prob = max(0.0, min(1.0, float(raw_prob.strip())))
                mapping[name] = prob
            except ValueError:
                continue
        return mapping

    def _sync_profile_probabilities(self, *, force_from_native: bool = False) -> int:
        """将 AstrBot 现有配置分组及其原生 TTS 概率同步到插件配置列表。"""
        trig = self.config.get("trigger_settings")
        if not isinstance(trig, dict):
            return 0
        existing = self._parse_profile_probabilities()
        default_prob = max(
            0.0, min(1.0, float(trig.get("default_probability", 0.3)))
        )

        changed = False
        synced_count = 0
        raw_list = [] if force_from_native else list(trig.get("profile_probabilities") or [])
        if force_from_native:
            existing.clear()
            changed = True

        for conf_id, conf_name, native_prob in self._get_all_astrbot_profiles():
            target_prob = native_prob if native_prob is not None else default_prob
            if conf_name not in existing and conf_id not in existing:
                raw_list.append(f"{conf_name}|{target_prob}")
                existing[conf_name] = target_prob
                changed = True
                synced_count += 1

        if changed:
            trig["profile_probabilities"] = raw_list
            if isinstance(self.config, AstrBotConfig):
                try:
                    self.config.save_config()
                    logger.info("[BetaTTS] 已同步 AstrBot 配置分组及原生概率到插件设置")
                except Exception as e:
                    logger.warning(f"[BetaTTS] 保存同步后的分组概率失败: {e}")
        return synced_count

    def _get_profile_probability(self, umo: str) -> tuple[str, float]:
        """根据 UMO 解析命中的 AstrBot 分组及对应触发概率。"""
        default_prob = max(
            0.0,
            min(1.0, float(self._cfg("trigger_settings", "default_probability", 0.3))),
        )
        mapping = self._parse_profile_probabilities()
        conf_id, conf_name = self._get_profile_id_and_name(umo)

        if conf_name in mapping:
            return conf_name, mapping[conf_name]
        if conf_id in mapping:
            return conf_name, mapping[conf_id]
        return conf_name, default_prob

    def _parse_scoped_languages(self, list_key: str) -> dict[str, str]:
        """解析分组级或单窗口级语言映射列表（返回 目标语言文本 或 _FORCE_ORIGINAL_MARKER）。"""
        raw_list = self._cfg("llm_optimizer_settings", list_key, []) or []
        mapping: dict[str, str] = {}
        for item in raw_list:
            if not isinstance(item, str) or "|" not in item:
                continue
            target_key, raw_lang = item.split("|", 1)
            target_key = target_key.strip()
            raw_lang = raw_lang.strip()
            if not target_key or not raw_lang:
                continue
            cleaned = clean_target_language(raw_lang)
            mapping[target_key] = cleaned if cleaned else _FORCE_ORIGINAL_MARKER
        return mapping

    @staticmethod
    def _update_scoped_list(
        opt_cfg: dict[str, Any], list_key: str, target_key: str, value: str | None
    ) -> None:
        """更新或移除 '键|值' 格式列表中的指定条目（value=None 表示移除条目）。"""
        raw_list = list(opt_cfg.get(list_key) or [])
        new_list: list[str] = []
        updated = False
        for item in raw_list:
            if isinstance(item, str) and "|" in item:
                k, _ = item.split("|", 1)
                if k.strip() == target_key:
                    if value is not None and not updated:
                        new_list.append(f"{target_key}|{value}")
                        updated = True
                    continue
            new_list.append(item)
        if value is not None and not updated:
            new_list.append(f"{target_key}|{value}")
        opt_cfg[list_key] = new_list

    def _resolve_global_language(self) -> str:
        """解析全局默认朗读语言（空字符串表示保持原文）。"""
        raw_global = str(
            self._cfg("llm_optimizer_settings", "tts_language", "") or ""
        ).strip()
        return clean_target_language(raw_global)

    def _resolve_effective_language(
        self, event: AstrMessageEvent, *, ignore_session: bool = False
    ) -> tuple[str, str]:
        """按优先级解析生效朗读语言：单轮工具 > 单窗口 > 所在分组 > 全局。"""
        if not ignore_session:
            if event.get_extra("_beta_tts_language_force_original", False):
                return "", "单轮工具指定原文"
            from_tool = str(event.get_extra("_beta_tts_language", "") or "").strip()
            if from_tool:
                return from_tool, "单轮工具指定"

            umo = event.unified_msg_origin
            session_map = self._parse_scoped_languages("session_languages")
            if umo in session_map:
                val = session_map[umo]
                if val == _FORCE_ORIGINAL_MARKER:
                    return "", "当前窗口强制原文"
                return val, "当前窗口"
        else:
            umo = event.unified_msg_origin

        conf_id, conf_name = self._get_profile_id_and_name(umo)
        profile_map = self._parse_scoped_languages("profile_languages")
        prof_val = profile_map.get(conf_name) or profile_map.get(conf_id)
        if prof_val:
            if prof_val == _FORCE_ORIGINAL_MARKER:
                return "", f"分组 '{conf_name}' 强制原文"
            return prof_val, f"分组 '{conf_name}'"

        global_lang = self._resolve_global_language()
        if global_lang:
            return global_lang, "全局设置"
        return "", "默认原文"

    # =========================================================================
    # LLM 主动请求接口：工具 + 提示词注入
    # =========================================================================

    @llm_tool(name="request_voice_reply")
    async def request_voice_reply(
        self, event: AstrMessageEvent, language: str = ""
    ) -> str:
        """当你希望本轮回复使用语音发送给用户时调用此工具。不要与 [voice] 标记同时使用。

        Args:
            language(string): 可选。用户要求用特定语言/方言说语音时填写（如 English、Japanese、粤语，或填 original 强制按原文语言朗读）；语音会自动翻译成该语言朗读，文字回复照常用原来的语言写。没有要求就留空。
        """
        event.set_extra("_beta_tts_tool_requested", True)
        raw_lang = str(language or "").strip()
        if raw_lang:
            cleaned = clean_target_language(raw_lang)
            if not cleaned:
                event.set_extra("_beta_tts_language_force_original", True)
                return "已标记本轮回复按原文语言发送语音，请直接正常回复用户，无需再添加 [voice] 标记。"
            event.set_extra("_beta_tts_language", cleaned)
            if not self._is_optimizer_enabled():
                return (
                    f"已标记本轮回复使用语音发送（当前未启用小模型自动翻译，若需使用「{cleaned}」请直接用对应语言回复）。"
                    "无需再添加 [voice] 标记。"
                )
            return (
                f"已标记本轮回复使用语音发送，语音会自动翻译为「{cleaned}」朗读。"
                "请直接用正常聊天语言回复用户，不用自己翻译，也无需再添加 [voice] 标记。"
            )
        return "已标记本轮回复使用语音发送，请直接正常回复用户，无需再添加 [voice] 标记。"

    @filter.on_llm_request()
    async def on_llm_request(
        self, event: AstrMessageEvent, req: ProviderRequest
    ) -> None:
        if not self.config.get("enabled", True):
            return

        # 若关闭工具开关，则从本次请求工具集中移除 request_voice_reply
        if not self._cfg("trigger_settings", "enable_llm_tool", True) and req.func_tool:
            try:
                req.func_tool.remove_tool("request_voice_reply")
            except Exception:
                pass

        # 注入 [voice] 提示词
        if self._cfg("trigger_settings", "enable_voice_tag", True) and self._cfg(
            "trigger_settings", "inject_voice_prompt", True
        ):
            prompt_text = str(
                self._cfg("trigger_settings", "voice_prompt_text", "") or ""
            ).strip()
            if prompt_text and prompt_text not in (req.system_prompt or ""):
                req.system_prompt = (
                    f"{req.system_prompt}\n\n{prompt_text}"
                    if req.system_prompt
                    else prompt_text
                )

    # =========================================================================
    # 核心消息处理流水线（第 1~4 步）
    # =========================================================================

    @filter.on_decorating_result()
    async def on_decorating_result(self, event: AstrMessageEvent) -> None:
        if not self.config.get("enabled", True):
            return

        result = event.get_result()
        is_stream = (
            result is not None
            and result.result_content_type == ResultContentType.STREAMING_FINISH
        )
        if not result or not result.chain or not (result.is_llm_result() or is_stream):
            return
        if is_stream and event.get_extra("action_type") == "live":
            return

        plain_comps = [c for c in result.chain if isinstance(c, Plain)]
        if not plain_comps:
            return

        raw_text = "\n".join(c.text for c in plain_comps if c.text).strip()
        if not raw_text:
            return

        # 步骤 1：剥离 [voice] 占位符，并合并工具标记（幂等去重）
        enable_tag = bool(self._cfg("trigger_settings", "enable_voice_tag", True))
        voice_tag = str(self._cfg("trigger_settings", "voice_tag", "[voice]") or "[voice]")
        cleaned_text, has_voice_tag = self._strip_voice_tag(
            raw_text, voice_tag if enable_tag else ""
        )
        if has_voice_tag:
            self._update_plain_text_in_chain(result.chain, voice_tag)

        if not cleaned_text:
            return

        has_tool_flag = bool(event.get_extra("_beta_tts_tool_requested", False))
        force_tts = has_voice_tag or has_tool_flag

        if not force_tts:
            profile_name, prob = self._get_profile_probability(event.unified_msg_origin)
            roll = random.random()
            if self._is_debug():
                logger.info(
                    f"[BetaTTS] 分组 '{profile_name}' 概率={prob:.2f}, roll={roll:.3f}"
                )
            if roll > prob:
                return
        elif self._is_debug():
            logger.info(
                f"[BetaTTS] AI 主动触发语音 (tag={has_voice_tag}, tool={has_tool_flag})"
            )

        # 获取 TTS Provider（优先插件指定，其次会话当前）
        tts_provider = await self._resolve_tts_provider(event.unified_msg_origin)
        if tts_provider is None:
            logger.warning("[BetaTTS] 未找到可用的 TTS Provider，跳过语音合成")
            return

        # 步骤 2：字数硬上限拦截（超过 500 中文字默认拦下）
        max_len = int(self._cfg("llm_optimizer_settings", "max_tts_length", 500) or 0)
        cjk_count = len(re.findall(r"[\u4e00-\u9fff]", cleaned_text))
        if max_len > 0 and (cjk_count > max_len or len(cleaned_text) > max_len * 2):
            if self._is_debug():
                logger.info(
                    f"[BetaTTS] 文本中文字数 {cjk_count}（总长 {len(cleaned_text)}）超过上限 {max_len}，默认拦下不朗读"
                )
            return

        # 步骤 3：小模型决策优化（若关闭 enable_optimizer 则直通本地规则清洗）
        speak_text = cleaned_text
        emotion = "auto"
        sound_effect = "none"
        prosody: dict[str, Any] = {}

        model_name = self._resolve_minimax_model_name(tts_provider)
        spec = get_minimax_spec(model_name=model_name)
        target_language, lang_source = self._resolve_effective_language(event)

        if self._is_optimizer_enabled():
            opt = await self._run_llm_optimizer(
                event,
                cleaned_text,
                tts_provider,
                force_tts=force_tts,
                target_language=target_language,
                lang_source=lang_source,
            )
            if opt is None and target_language:
                logger.warning(
                    f"[BetaTTS] 小模型未返回结果，无法翻译成 {target_language}，回退朗读原文"
                )
            if opt is not None:
                if opt.get("can_speak") in (False, "false", "False"):
                    if self._is_debug():
                        logger.info("[BetaTTS] 小模型判定本条内容不适合朗读，仅发送文字")
                    return
                speak_text = opt.get("text") or cleaned_text
                emotion = opt.get("emotion") or "auto"
                sound_effect = opt.get("sound_effects") or "none"
                prosody = dict(opt)
            elif "```" in cleaned_text:
                if self._is_debug():
                    logger.info("[BetaTTS] 小模型未返回结果且正文含代码块，跳过朗读")
                return
        else:
            if "```" in cleaned_text:
                if self._is_debug():
                    logger.info("[BetaTTS] 已关闭小模型优化且正文含代码块，跳过朗读")
                return
            if self._is_debug():
                logger.info("[BetaTTS] 已关闭小模型优化，直通本地清洗合成")

        speak_text = self._sanitize_by_switches(
            speak_text,
            model_name=model_name,
        )
        if not speak_text.strip():
            return

        # 步骤 4：发送给 MiniMax 中转服务并组装 Record
        try:
            audio_path = await self._synthesize_audio(
                tts_provider=tts_provider,
                text=speak_text,
                emotion=emotion,
                sound_effect=sound_effect,
                prosody=prosody,
                spec=spec,
            )
        except Exception as e:
            logger.error(f"[BetaTTS] 语音合成失败，回退为文本发送: {e}", exc_info=True)
            return

        if not audio_path:
            return

        record_comp = await self._build_record_component(audio_path, speak_text)

        if is_stream:
            # 流式输出文字已发送完毕，respond 阶段会直接跳过 STREAMING_FINISH，这里主动补发整条语音
            try:
                await event.send(MessageChain(chain=[record_comp]))
            except Exception as e:
                logger.error(f"[BetaTTS] 流式结束补发语音失败: {e}", exc_info=True)
            return

        dual_output = bool(self._cfg("trigger_settings", "dual_output", False))

        new_chain = []
        inserted_record = False
        for comp in result.chain:
            if isinstance(comp, Plain):
                if not inserted_record:
                    new_chain.append(record_comp)
                    inserted_record = True
                if dual_output and comp.text.strip():
                    new_chain.append(comp)
            else:
                new_chain.append(comp)

        result.chain = new_chain

    # =========================================================================
    # 辅助方法：标记清理、Jev、小模型、MiniMax 中转调用
    # =========================================================================

    @staticmethod
    def _remove_tag(text: str, tag: str) -> str:
        """去掉标记及其两侧水平空格，保留换行（避免影响按空行分段回复）。"""
        text = re.sub(rf"[ \t]*{re.escape(tag)}[ \t]*", " ", text)
        text = re.sub(r"[ \t]+(?=\n)|(?<=\n)[ \t]+", "", text)
        return text.strip()

    @staticmethod
    def _strip_voice_tag(text: str, tag: str) -> tuple[str, bool]:
        if not tag or tag not in text:
            return text.strip(), False
        return BetaTTSPlugin._remove_tag(text, tag), True

    @staticmethod
    def _update_plain_text_in_chain(chain: list, tag: str) -> None:
        if not tag:
            return
        for comp in chain:
            if isinstance(comp, Plain) and tag in comp.text:
                comp.text = BetaTTSPlugin._remove_tag(comp.text, tag)

    @staticmethod
    def _extract_msg_text(content: Any) -> str:
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    txt = str(part.get("text", "")).strip()
                    if txt:
                        parts.append(txt)
            return " ".join(parts).strip()
        return ""

    async def _get_recent_context(self, umo: str, limit: int) -> list[dict[str, str]]:
        if limit <= 0:
            return []
        try:
            cm = self.context.conversation_manager
            cid = await cm.get_curr_conversation_id(umo)
            if not cid:
                return []
            conv = await cm.get_conversation(umo, cid)
            if not conv or not conv.history:
                return []
            history = (
                json.loads(conv.history)
                if isinstance(conv.history, str)
                else conv.history
            )
            if not isinstance(history, list):
                return []
            formatted: list[dict[str, str]] = []
            for msg in history:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role", ""))
                if role not in ("user", "assistant"):
                    continue
                content = self._extract_msg_text(msg.get("content"))
                if content:
                    formatted.append({"role": role, "content": content[:300]})
            return formatted[-limit:]
        except Exception as e:
            if self._is_debug():
                logger.warning(f"[BetaTTS] 读取最近上下文失败: {e}")
            return []

    def _resolve_minimax_model_name(self, tts_provider: Any) -> str:
        hint = str(self._cfg("model_settings", "minimax_model_hint", "auto") or "auto").strip()
        if hint and hint != "auto":
            return hint
        model_name = ""
        if hasattr(tts_provider, "get_model"):
            model_name = str(tts_provider.get_model() or "").strip()
        if not model_name:
            p_cfg = getattr(tts_provider, "provider_config", {}) or {}
            model_name = str(p_cfg.get("model", "") or "").strip()
        return model_name or "speech-2.8-hd"

    async def _run_llm_optimizer(
        self,
        event: AstrMessageEvent,
        text: str,
        tts_provider: Any,
        *,
        force_tts: bool = False,
        target_language: str = "",
        lang_source: str = "",
    ) -> dict[str, Any] | None:
        umo = event.unified_msg_origin
        llm_id = str(self._cfg("model_settings", "llm_provider_id", "") or "").strip()
        if not llm_id:
            try:
                using_provider = self.context.get_using_provider(umo=umo)
                if using_provider:
                    llm_id = using_provider.meta().id
            except Exception:
                llm_id = ""

        if not llm_id:
            logger.warning("[BetaTTS] 未配置语音优化小模型，跳过优化直接朗读原文")
            return None

        allow_emotion = bool(
            self._cfg("llm_optimizer_settings", "allow_emotion", True)
        )
        allow_interjections = bool(
            self._cfg("llm_optimizer_settings", "allow_interjections", True)
        )
        allow_pauses = bool(self._cfg("llm_optimizer_settings", "allow_pauses", True))
        allow_sfx = bool(
            self._cfg("llm_optimizer_settings", "allow_sound_effects", False)
        )
        allow_prosody = bool(
            self._cfg("llm_optimizer_settings", "allow_prosody_control", True)
        )
        can_speak_guidelines = str(
            self._cfg("llm_optimizer_settings", "can_speak_guidelines", "") or ""
        ).strip()
        ctx_cnt = int(
            self._cfg("llm_optimizer_settings", "context_message_count", 4) or 4
        )
        model_name = self._resolve_minimax_model_name(tts_provider)
        custom_prompt = str(
            self._cfg("llm_optimizer_settings", "custom_optimize_prompt", "") or ""
        ).strip()

        guidelines = (
            can_speak_guidelines
            or "日常对话、问候、故事、解释和情绪表达都适合朗读；仅纯代码块、长链接、复杂表格或报错堆栈不适合朗读。如果用户在最新消息中明确要求朗读/用语音，或 ai_forced_voice 为 true，应尽量判定 can_speak=true 并做口语化精简。"
        )
        spec = get_minimax_spec(model_name=model_name)
        recent_context = await self._get_recent_context(umo, ctx_cnt)
        user_msg = str(getattr(event, "message_str", "") or "")[:300]
        is_group = bool(event.get_group_id()) if hasattr(event, "get_group_id") else (":GroupMessage:" in umo)
        sender_name = str(event.get_sender_name() or "").strip() if hasattr(event, "get_sender_name") else ""
        if self._is_debug():
            lang_desc = (
                f"{target_language} [{lang_source}]"
                if target_language
                else f"原文 [{lang_source or '默认'}]"
            )
            logger.info(
                f"[BetaTTS] 上下文注入: 场景={'群聊' if is_group else '私聊'}, "
                f"历史条数={len(recent_context)}, 当前用户={sender_name or '-'}, 当前消息={user_msg!r}, "
                f"朗读语言={lang_desc}"
            )
        system_prompt, user_prompt = build_optimizer_prompts(
            spec,
            text=text,
            guidelines=guidelines,
            recent_context=recent_context,
            user_msg=user_msg,
            force_tts=force_tts,
            is_group=is_group,
            sender_name=sender_name,
            allow_emotion=allow_emotion,
            allow_interjections=allow_interjections,
            allow_pauses=allow_pauses,
            allow_sfx=allow_sfx,
            allow_prosody=allow_prosody,
            custom_prompt=custom_prompt,
            target_language=target_language,
        )

        if self._is_prompt_log_enabled():
            logger.info(
                f"[BetaTTS] 小模型完整系统提示词:\n{system_prompt}\n\n"
                f"[BetaTTS] 小模型完整上下文与输入:\n{user_prompt}"
            )

        try:
            resp = await self.context.llm_generate(
                chat_provider_id=llm_id,
                prompt=user_prompt,
                system_prompt=system_prompt,
            )
            raw = (resp.completion_text or "").strip()
            parsed = self._parse_json_object(raw)
            if self._is_debug():
                logger.info(f"[BetaTTS] 小模型优化结果: {parsed}")
            return parsed
        except Exception as e:
            logger.warning(f"[BetaTTS] 小模型优化失败，回退原文: {e}")
            return None

    @staticmethod
    def _parse_json_object(raw: str) -> dict[str, Any] | None:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
        try:
            data = json.loads(cleaned)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            m = re.search(r"\{[\s\S]*\}", cleaned)
            if not m:
                return None
            try:
                data = json.loads(m.group(0))
                return data if isinstance(data, dict) else None
            except json.JSONDecodeError:
                return None

    def _sanitize_by_switches(self, text: str, *, model_name: str = "") -> str:
        spec = get_minimax_spec(model_name=model_name)
        return sanitize_text_for_spec(
            text,
            spec,
            allow_interjections=bool(
                self._cfg("llm_optimizer_settings", "allow_interjections", True)
            ),
            allow_pauses=bool(
                self._cfg("llm_optimizer_settings", "allow_pauses", True)
            ),
        )

    # =========================================================================
    # 第 4 步：对接 minimaxTTS-openai-adapter 与 Record 组装
    # =========================================================================

    async def _resolve_tts_provider(self, umo: str):
        tts_id = str(self._cfg("model_settings", "tts_provider_id", "") or "").strip()
        if tts_id:
            provider = self.context.get_provider_by_id(tts_id)
            if provider is not None:
                return provider
        return await self.context.get_using_tts_provider_async(umo)

    async def _synthesize_audio(
        self,
        *,
        tts_provider: Any,
        text: str,
        emotion: str,
        sound_effect: str,
        prosody: dict[str, Any] | None = None,
        spec: PlatformPromptSpec | None = None,
    ) -> str:
        meta_type = ""
        if hasattr(tts_provider, "meta"):
            meta_type = str(tts_provider.meta().type or "")

        # 对接 OpenAI TTS 兼容的 minimaxTTS-openai-adapter
        if meta_type == "openai_tts_api":
            return await self._call_minimax_adapter(
                tts_provider=tts_provider,
                text=text,
                emotion=emotion,
                sound_effect=sound_effect,
                prosody=prosody or {},
                spec=spec,
            )

        # 兜底：若选了其他 TTS Provider，走标准 get_audio
        return await tts_provider.get_audio(text)

    async def _call_minimax_adapter(
        self,
        *,
        tts_provider: Any,
        text: str,
        emotion: str,
        sound_effect: str,
        prosody: dict[str, Any],
        spec: PlatformPromptSpec | None = None,
    ) -> str:
        return await call_minimax_adapter(
            http_client=self._http_client,
            tts_provider=tts_provider,
            text=text,
            emotion=emotion,
            sound_effect=sound_effect,
            prosody=prosody,
            allow_emotion=bool(
                self._cfg("llm_optimizer_settings", "allow_emotion", True)
            ),
            allow_sound_effects=bool(
                self._cfg("llm_optimizer_settings", "allow_sound_effects", False)
            ),
            allow_prosody_control=bool(
                self._cfg("llm_optimizer_settings", "allow_prosody_control", True)
            ),
            spec=spec,
            debug_mode=self._is_debug(),
        )

    async def _build_record_component(self, audio_path: str, text: str) -> Record:
        global_cfg = self.context.get_config()
        tts_cfg = global_cfg.get("provider_tts_settings", {})
        use_file_service = bool(tts_cfg.get("use_file_service", False))
        callback_api_base = str(global_cfg.get("callback_api_base", "") or "")

        url = None
        if use_file_service and callback_api_base:
            token = await file_token_service.register_file(audio_path)
            url = f"{callback_api_base}/api/file/{token}"

        return Record(
            file=url or audio_path,
            url=url or audio_path,
            text=text,
        )

    # =========================================================================
    # 管理员命令：查看与快捷调整分组概率
    # =========================================================================

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("beta_tts_sync")
    async def cmd_sync_profiles(self, event: AstrMessageEvent):
        """从 AstrBot 原生各配置分组重新拉取 trigger_probability 覆盖刷新插件列表。"""
        count = self._sync_profile_probabilities(force_from_native=True)
        mapping = self._parse_profile_probabilities()
        lines = [f"✅ 已从 AstrBot 原生配置同步 {count} 个分组概率："]
        for name, prob in mapping.items():
            lines.append(f"• {name}: {prob:.2f}")
        yield event.plain_result("\n".join(lines))

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("beta_tts_profiles")
    async def cmd_list_profiles(self, event: AstrMessageEvent):
        """查看当前所有 AstrBot 配置分组及其语音触发概率。"""
        self._sync_profile_probabilities()
        mapping = self._parse_profile_probabilities()
        current_name, current_prob = self._get_profile_probability(
            event.unified_msg_origin
        )
        lines = ["📊 小贝的智能语音优化（MiniMax专用）分组概率："]
        for name, prob in mapping.items():
            mark = " ← 当前会话" if name == current_name else ""
            lines.append(f"• {name}: {prob:.2f}{mark}")
        lines.append("\n修改命令：/beta_tts_prob 分组名 概率（如 /beta_tts_prob default 0.5）")
        yield event.plain_result("\n".join(lines))

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("beta_tts_prob")
    async def cmd_set_prob(self, event: AstrMessageEvent):
        """设置指定配置分组的语音触发概率。"""
        parts = event.message_str.strip().split()
        if len(parts) < 3:
            yield event.plain_result("用法：/beta_tts_prob <分组名> <0~1概率>")
            return

        target_name = parts[1].strip()
        try:
            new_prob = max(0.0, min(1.0, float(parts[2].strip())))
        except ValueError:
            yield event.plain_result("❌ 概率必须是 0 到 1 之间的数字，例如 0.5")
            return

        trig = self.config.get("trigger_settings")
        if not isinstance(trig, dict):
            yield event.plain_result("❌ 配置格式异常")
            return

        raw_list = list(trig.get("profile_probabilities") or [])
        updated = False
        new_list = []
        for item in raw_list:
            if isinstance(item, str) and "|" in item:
                k, _ = item.split("|", 1)
                if k.strip() == target_name:
                    new_list.append(f"{target_name}|{new_prob}")
                    updated = True
                    continue
            new_list.append(item)

        if not updated:
            new_list.append(f"{target_name}|{new_prob}")

        trig["profile_probabilities"] = new_list
        if isinstance(self.config, AstrBotConfig):
            self.config.save_config()

        yield event.plain_result(f"✅ 已将分组 '{target_name}' 的语音概率更新为 {new_prob:.2f}")

    @staticmethod
    def _format_lang_display(lang: str) -> str:
        return lang if lang else "原文（不翻译）"

    @staticmethod
    def _format_scoped_val(val: str | None) -> str:
        if not val:
            return "未单独设置（继承上级）"
        if val == _FORCE_ORIGINAL_MARKER:
            return "强制原文（不翻译）"
        return val

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("beta_tts_lang")
    async def cmd_set_language(self, event: AstrMessageEvent):
        """查看或按「当前窗口 / 所在组 / 全部」设置语音朗读语言。"""
        opt_cfg = self.config.get("llm_optimizer_settings")
        if not isinstance(opt_cfg, dict):
            yield event.plain_result("❌ 配置格式异常")
            return

        umo = event.unified_msg_origin
        conf_id, conf_name = self._get_profile_id_and_name(umo)
        raw_tail = event.message_str.strip().split(maxsplit=1)
        arg_str = raw_tail[1].strip() if len(raw_tail) > 1 else ""

        if not arg_str:
            eff_lang, eff_src = self._resolve_effective_language(event)
            global_lang = self._resolve_global_language()
            profile_map = self._parse_scoped_languages("profile_languages")
            session_map = self._parse_scoped_languages("session_languages")
            curr_prof_val = profile_map.get(conf_name) or profile_map.get(conf_id)
            curr_sess_val = session_map.get(umo)
            opt_state = (
                "已开启"
                if self._is_optimizer_enabled()
                else "已关闭（不自动翻译文本）"
            )
            lines = [
                f"🌐 当前窗口生效语言：{self._format_lang_display(eff_lang)}（来源：{eff_src}）",
                f"🧠 小模型语音优化：{opt_state}",
                "",
                "📌 三级配置状态：",
                f"• 全部（all）：{self._format_lang_display(global_lang)}",
                f"• 所在组（group: {conf_name}）：{self._format_scoped_val(curr_prof_val)}",
                f"• 当前窗口（here）：{self._format_scoped_val(curr_sess_val)}",
            ]
            other_profs = [
                f"{k}={self._format_scoped_val(v)}"
                for k, v in profile_map.items()
                if k not in (conf_name, conf_id)
            ]
            if other_profs:
                lines.append(f"• 其他已设分组：{', '.join(other_profs)}")
            lines.extend([
                "",
                "用法示例：",
                "• /beta_tts_lang here 日语   （仅当前窗口生效）",
                "• /beta_tts_lang group 粤语  （当前所在分组生效）",
                "• /beta_tts_lang group 分组名 英语 （指定分组生效）",
                "• /beta_tts_lang all 英语    （全部会话生效，可简写 /beta_tts_lang 英语）",
                "• 将语言替换为 off 强制朗读原文，替换为 reset 清除单窗口/分组覆盖",
            ])
            yield event.plain_result("\n".join(lines))
            return

        tokens = arg_str.split()
        head_low = tokens[0].lower()

        scope = "all"
        target_profile = conf_name
        lang_input = arg_str

        if head_low in _SCOPE_SESSION_WORDS:
            if len(tokens) < 2:
                yield event.plain_result("用法：/beta_tts_lang here <语言|off|reset>")
                return
            scope = "here"
            lang_input = arg_str.split(maxsplit=1)[1].strip()
        elif head_low in _SCOPE_GLOBAL_WORDS:
            if len(tokens) < 2:
                yield event.plain_result("用法：/beta_tts_lang all <语言|off>")
                return
            scope = "all"
            lang_input = arg_str.split(maxsplit=1)[1].strip()
        elif head_low in _SCOPE_PROFILE_WORDS:
            if len(tokens) < 2:
                yield event.plain_result(
                    "用法：/beta_tts_lang group <语言|off|reset> 或 /beta_tts_lang group <分组名> <语言|off|reset>"
                )
                return
            scope = "group"
            rest = arg_str.split(maxsplit=1)[1].strip()
            if len(tokens) >= 3 and "," not in tokens[1]:
                target_profile = tokens[1].strip()
                lang_input = rest.split(maxsplit=1)[1].strip()
            else:
                lang_input = rest

        low_lang = lang_input.lower()
        is_reset = low_lang in _RESET_WORDS
        resolved = "" if is_reset else clean_target_language(lang_input)

        extra_notes: list[str] = []
        if resolved and not self._is_optimizer_enabled():
            extra_notes.append(
                "ℹ️ 当前已关闭「小模型语音决策与优化」，不会自动翻译文本；如需自动翻译可发送 /beta_tts_opt on 开启。"
            )

        if scope == "all":
            opt_cfg["tts_language"] = resolved
            msg = (
                f"✅ 已将【全部会话】默认朗读语言设为「{resolved}」，文字消息保持原文。"
                if resolved
                else "✅ 已将【全部会话】默认恢复为朗读原文，不再翻译。"
            )
        elif scope == "group":
            if is_reset:
                self._update_scoped_list(opt_cfg, "profile_languages", target_profile, None)
                msg = f"✅ 已清除分组 '{target_profile}' 的单独语言设置，恢复继承全局配置。"
            elif resolved == "":
                if self._resolve_global_language():
                    self._update_scoped_list(
                        opt_cfg, "profile_languages", target_profile, "original"
                    )
                    msg = f"✅ 已将分组 '{target_profile}' 设为强制朗读原文（不受全局语言设置影响）。"
                else:
                    self._update_scoped_list(
                        opt_cfg, "profile_languages", target_profile, None
                    )
                    msg = f"✅ 分组 '{target_profile}' 已恢复朗读原文。"
            else:
                self._update_scoped_list(
                    opt_cfg, "profile_languages", target_profile, resolved
                )
                msg = f"✅ 已将分组 '{target_profile}' 的语音朗读语言设为「{resolved}」。"
        else:
            if is_reset:
                self._update_scoped_list(opt_cfg, "session_languages", umo, None)
                parent_lang, parent_src = self._resolve_effective_language(
                    event, ignore_session=True
                )
                msg = (
                    f"✅ 已清除【当前窗口】的单独语言设置，恢复跟随上级（当前生效：{self._format_lang_display(parent_lang)}，来源：{parent_src}）。"
                )
            elif resolved == "":
                parent_lang, _ = self._resolve_effective_language(
                    event, ignore_session=True
                )
                if parent_lang:
                    self._update_scoped_list(
                        opt_cfg, "session_languages", umo, "original"
                    )
                    msg = "✅ 已将【当前窗口】设为强制朗读原文（不受分组或全局语言影响；发 /beta_tts_lang here reset 可恢复跟随）。"
                else:
                    self._update_scoped_list(opt_cfg, "session_languages", umo, None)
                    msg = "✅ 【当前窗口】已恢复朗读原文。"
            else:
                self._update_scoped_list(opt_cfg, "session_languages", umo, resolved)
                msg = f"✅ 已将【当前窗口】的语音朗读语言设为「{resolved}」，文字消息保持原文。"

        if isinstance(self.config, AstrBotConfig):
            self.config.save_config()

        if extra_notes:
            msg = msg + "\n" + "\n".join(extra_notes)
        yield event.plain_result(msg)

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("beta_tts_opt")
    async def cmd_toggle_optimizer(self, event: AstrMessageEvent):
        """快捷查看或开关「小模型语音决策与优化」（enable_optimizer）。"""
        opt_cfg = self.config.get("llm_optimizer_settings")
        if not isinstance(opt_cfg, dict):
            yield event.plain_result("❌ 配置格式异常")
            return

        parts = event.message_str.strip().split()
        arg = parts[1].strip().lower() if len(parts) > 1 else ""
        if arg in ("on", "true", "1", "开", "开启"):
            new_val = True
        elif arg in ("off", "false", "0", "关", "关闭"):
            new_val = False
        elif not arg:
            new_val = not self._is_optimizer_enabled()
        else:
            yield event.plain_result("用法：/beta_tts_opt [on|off]")
            return

        opt_cfg["enable_optimizer"] = new_val
        if isinstance(self.config, AstrBotConfig):
            self.config.save_config()
        state = "开启" if new_val else "关闭"
        desc = (
            "语音合成前将由轻量小模型执行可朗读判断、口语清洗、情绪标注与多语言翻译。"
            if new_val
            else "已跳过轻量小模型调用，仅执行本地字数上限拦截与括号清洗后直接合成语音。"
        )
        yield event.plain_result(f"✅ 已{state}小模型语音决策与优化（enable_optimizer={new_val}）。\n{desc}")

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("beta_tts_debug")
    async def cmd_toggle_debug(self, event: AstrMessageEvent):
        """快捷开关调试日志（debug_mode）或完整上下文日志（log_prompt_detail）。"""
        parts = event.message_str.strip().split()
        arg = parts[1].strip().lower() if len(parts) > 1 else ""

        if arg in ("prompt", "context", "ctx"):
            new_val = not self._is_prompt_log_enabled()
            self.config["log_prompt_detail"] = new_val
            if isinstance(self.config, AstrBotConfig):
                self.config.save_config()
            state = "开启" if new_val else "关闭"
            yield event.plain_result(f"✅ 已{state}完整上下文与提示词日志（log_prompt_detail={new_val}）")
            return

        if arg in ("on", "true", "1", "开"):
            new_val = True
        elif arg in ("off", "false", "0", "关"):
            new_val = False
        else:
            new_val = not self._is_debug()

        self.config["debug_mode"] = new_val
        if isinstance(self.config, AstrBotConfig):
            self.config.save_config()
        state = "开启" if new_val else "关闭"
        yield event.plain_result(
            f"✅ 已{state}调试日志（debug_mode={new_val}）。\n"
            f"如需同时查看完整注入上下文，可发送：/beta_tts_debug context"
        )
