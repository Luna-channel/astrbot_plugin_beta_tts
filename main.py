from __future__ import annotations

import json
import random
import re
import uuid
from pathlib import Path
from typing import Any

import httpx

from astrbot.api import AstrBotConfig, llm_tool, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star, register
from astrbot.core import file_token_service
from astrbot.core.message.components import Plain, Record
from astrbot.core.utils.astrbot_path import get_astrbot_temp_path

PLUGIN_VERSION = "1.0.0"

# 与 minimaxTTS-openai-adapter-main/app.py 对齐的情绪与音效枚举
MINIMAX_EMOTIONS: dict[str, str] = {
    "auto": "自动判断，无明显单一情绪或日常平淡陈述",
    "happy": "开心、高兴、喜悦、撒娇、兴奋",
    "sad": "悲伤、难过、委屈、失落",
    "angry": "生气、愤怒、不满、训斥",
    "fearful": "恐惧、害怕、紧张、慌张",
    "disgusted": "厌恶、嫌弃、反感",
    "surprised": "惊讶、吃惊、震惊",
    "calm": "平静、冷静、舒缓、温柔安抚",
    "neutral": "中性、自然、客观陈述",
    "fluent": "流畅、生动、口语化闲聊",
    "whisper": "耳语、气声、低语、悄悄话",
}

MINIMAX_SOUND_EFFECTS = {
    "none",
    "spacious_echo",
    "auditorium_echo",
    "lofi_telephone",
    "robotic",
}

# Speech-2.8 原生 19 组语气词（MiniMax 引擎实际仅识别半角英文标签）
_ZH_TO_EN_INTERJECTIONS: dict[str, str] = {
    "笑声": "laughs",
    "轻笑": "chuckle",
    "咳嗽": "coughs",
    "清嗓子": "clear-throat",
    "呻吟": "groans",
    "正常换气": "breath",
    "喘气": "pant",
    "吸气": "inhale",
    "呼气": "exhale",
    "倒吸气": "gasps",
    "吸鼻子": "sniffs",
    "叹气": "sighs",
    "喷鼻息": "snorts",
    "打嗝": "burps",
    "咂嘴": "lip-smacking",
    "哼唱": "humming",
    "嘶嘶声": "hissing",
    "嗯": "emm",
    "喷嚏": "sneezes",
}
_ZH_INTERJECTION_RE = re.compile(
    r"[（(]\s*("
    + "|".join(re.escape(k) for k in sorted(_ZH_TO_EN_INTERJECTIONS, key=len, reverse=True))
    + r")\s*[）)]"
)
_EN_FULLWIDTH_INTERJECTION_RE = re.compile(
    r"（\s*(laughs|chuckle|coughs|clear-throat|groans|breath|pant|inhale|exhale|gasps|sniffs|sighs|snorts|burps|lip-smacking|humming|hissing|emm|sneezes)\s*）",
    re.IGNORECASE,
)
_INTERJECTION_TERMS = (*_ZH_TO_EN_INTERJECTIONS.values(), *_ZH_TO_EN_INTERJECTIONS.keys())
INTERJECTION_TAG_RE = re.compile(
    r"[（(]\s*(?:"
    + "|".join(re.escape(t) for t in sorted(_INTERJECTION_TERMS, key=len, reverse=True))
    + r")\s*[）)]",
    re.IGNORECASE,
)
PAUSE_TAG_RE = re.compile(r"<#\s*\d+(?:\.\d+)?\s*#>")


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
        try:
            info = self.context.astrbot_config_mgr.get_conf_info(umo)
            conf_id = str(info.get("id", "default"))
            conf_name = str(info.get("name", conf_id))
        except Exception:
            conf_id, conf_name = "default", "default"

        if conf_name in mapping:
            return conf_name, mapping[conf_name]
        if conf_id in mapping:
            return conf_name, mapping[conf_id]
        return conf_name, default_prob

    # =========================================================================
    # LLM 主动请求接口：工具 + 提示词注入
    # =========================================================================

    @llm_tool(name="request_voice_reply")
    async def request_voice_reply(self, event: AstrMessageEvent) -> str:
        """当你希望本轮回复使用语音发送给用户时调用此工具。不要与 [voice] 标记同时使用。"""
        event.set_extra("_beta_tts_tool_requested", True)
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
        if not result or not result.chain or not result.is_llm_result():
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

        # 步骤 3：小模型一次性完成“是否适合朗读 + 口语化优化 + 语气/情绪/停顿标注”
        speak_text = cleaned_text
        emotion = "auto"
        sound_effect = "none"
        prosody: dict[str, Any] = {}

        opt = await self._run_llm_optimizer(
            event, cleaned_text, tts_provider, force_tts=force_tts
        )
        if opt is not None:
            if opt.get("can_speak") in (False, "false", "False"):
                if self._is_debug():
                    logger.info("[BetaTTS] 小模型判定本条内容不适合朗读，仅发送文字")
                return
            speak_text = opt.get("text") or cleaned_text
            emotion = opt.get("emotion") or "auto"
            sound_effect = opt.get("sound_effects") or "none"
            prosody = opt
        elif "```" in cleaned_text:
            if self._is_debug():
                logger.info("[BetaTTS] 小模型未返回结果且正文含代码块，跳过朗读")
            return

        speak_text = self._sanitize_by_switches(speak_text)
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
            )
        except Exception as e:
            logger.error(f"[BetaTTS] 语音合成失败，回退为文本发送: {e}", exc_info=True)
            return

        if not audio_path:
            return

        record_comp = await self._build_record_component(audio_path, speak_text)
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
    def _strip_voice_tag(text: str, tag: str) -> tuple[str, bool]:
        if not tag or tag not in text:
            return text.strip(), False
        stripped = re.sub(rf"\s*{re.escape(tag)}\s*", " ", text).strip()
        return stripped, True

    @staticmethod
    def _update_plain_text_in_chain(chain: list, tag: str) -> None:
        if not tag:
            return
        pattern = re.compile(rf"\s*{re.escape(tag)}\s*")
        for comp in chain:
            if isinstance(comp, Plain) and tag in comp.text:
                comp.text = pattern.sub(" ", comp.text).strip()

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
            history = json.loads(conv.history)
            if not isinstance(history, list):
                return []
            recent = history[-limit:]
            formatted: list[dict[str, str]] = []
            for msg in recent:
                if isinstance(msg, dict):
                    role = str(msg.get("role", ""))
                    content = str(msg.get("content", ""))[:200]
                    if content:
                        formatted.append({"role": role, "content": content})
            return formatted
        except Exception as e:
            if self._is_debug():
                logger.warning(f"[BetaTTS] 读取最近上下文失败: {e}")
            return []

    def _is_speech_28_model(self, tts_provider: Any) -> bool:
        hint = str(self._cfg("model_settings", "minimax_model_hint", "auto") or "auto")
        if hint != "auto":
            return "2.8" in hint
        model_name = ""
        if hasattr(tts_provider, "get_model"):
            model_name = str(tts_provider.get_model() or "")
        return "2.8" in model_name

    async def _run_llm_optimizer(
        self,
        event: AstrMessageEvent,
        text: str,
        tts_provider: Any,
        *,
        force_tts: bool = False,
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
        is_28 = self._is_speech_28_model(tts_provider)
        custom_prompt = str(
            self._cfg("llm_optimizer_settings", "custom_optimize_prompt", "") or ""
        ).strip()

        rules = [
            "你是一位专业的语音导演与文本预处理专家，负责一次性完成：① 判断内容是否适合朗读（can_speak）；② 将台词预处理为自然、有呼吸感和真人感的 MiniMax TTS 文本，并输出严格 JSON。",
            "【零、是否适合朗读判断（can_speak）】",
            f"0. 判断准则：{can_speak_guidelines or '日常对话、问候、故事、解释和情绪表达都适合朗读；仅纯代码块、长链接、复杂表格或报错堆栈不适合朗读。如果用户在最新消息中明确要求朗读/用语音，或 ai_forced_voice 为 true，应尽量判定 can_speak=true 并做口语化精简。'}",
            "   若判定为 false，直接返回 {\"can_speak\": false} 即可。",
            "",
            "【一、文本清理与忠实保留（最高优先级）】",
            "1. 仅移除或处理确实无法朗读的内容（颜文字、装饰符号 ★♪♥、Emoji、Markdown 标记 ** ## 反引号、纯舞台动作旁白、长链接/代码块）。",
            "2. 将网络缩写或数字口癖转为可读口语（如 233→哈哈哈、666→厉害、555→呜呜呜），长链接/代码简化为口语概称。",
            "3. 【铁律】只要不是不能朗读的内容，一律逐字输出原本的语言与原话！严禁翻译、严禁改换语种（英文保留英文、日文保留日文、粤语保留粤语、中英混杂保留原样），严禁擅自改写措辞或扩写剧情。",
            "",
            "【二、情绪与声音控制字段】",
            "4. emotion（必选）：【默认原则】如果没有特别明确、强烈的单一情绪（如大哭、暴怒、耳语悄悄话、明显撒娇开心等），一律优先填 \"auto\"（让语音模型自然发挥）；仅在情绪非常明确时从以下选项中选择：",
            "   - auto: 默认首选，日常对话/平淡陈述/混合情绪",
            "   - happy: 开心、撒娇、兴奋、轻快上扬",
            "   - sad: 悲伤、委屈、低落、失落",
            "   - angry: 生气、恼怒、不满、训斥",
            "   - fearful: 害怕、紧张、慌张",
            "   - disgusted: 厌恶、嫌弃、反感",
            "   - surprised: 惊讶、吃惊、震惊",
            "   - calm: 平静、温柔安抚、舒缓淡定",
            "   - neutral: 中性、自然、客观叙述",
            "   - fluent: 生动、流畅、日常闲聊口语感",
            "   - whisper: 耳语、气声、低语、贴近耳朵说悄悄话",
        ]

        if allow_interjections and is_28:
            rules.extend([
                "",
                "【三、原生语气词（speech-2.8 支持，必须严格使用半角英文圆括号标签，禁止输出中文括号词）】",
                "5. 可用英文标签与用法指导（每段台词建议 0~2 处，点到为止，禁止堆砌）：",
                "   - 笑意/俏皮：(chuckle) 轻笑、微微笑意；(laughs) 开心大笑；(humming) 心情很好哼唱。",
                "   - 呼吸/节奏：(breath) 长句间自然换气；(inhale) 吸气；(exhale) 呼气；(pant) 跑动喘气；(gasps) 震惊倒吸气。",
                "   - 情绪/叹息：(sighs) 叹气、无奈或松一口气；(groans) 撒娇抱怨或疲惫呻吟；(sniffs) 委屈吸鼻子；(snorts) 傲娇喷鼻息。",
                "   - 口语/动作：(emm) 思考犹豫嗯；(clear-throat) 清嗓子准备开口；(coughs) 咳嗽掩饰尴尬；(lip-smacking) 嘴馋咂嘴；(hissing) 嘶嘶声、(burps) 打嗝、(sneezes) 喷嚏 仅在明确场景使用。",
                "   - 语气助词与拟声词尽量替换：若对话中出现拟声词或可对应发声的语气助词（如“咳咳”→(coughs) 或 (clear-throat)、“噗嗤/嘻嘻/呵呵”→(chuckle)、“唉/哎”→(sighs)、“哼”→(snorts)、“阿嚏”→(sneezes)、独立大笑“哈哈哈”→(laughs)、“唔/嗯...”→(emm)），尽量替换为对应的半角英文标签；若没有合适对应（如普通句尾助词“呀/呢/嘛/啦”等），则保留原样，切勿强求硬塞。",
                "   示例：\"喂？(chuckle) 猜猜我现在在干嘛呀？\"",
            ])
        else:
            rules.append("5. 【禁止】在 text 中加入任何括号语气词（如 (laughs)、(chuckle)、(sighs)、(轻笑)、(叹气) 等）。")

        if allow_pauses:
            rules.extend([
                "",
                "【四、停顿控制（写在 text 正文中）】",
                "6. 可在转折、思考、卖关子或换气处插入 <#秒数#>（支持 0.01~99.99，日常对话推荐 0.3~1.2），切忌每句都加：",
                "   - 短停顿/犹豫：<#0.3#> ~ <#0.5#>",
                "   - 明显转折/吊胃口：<#0.8#> ~ <#1.2#>",
                "   示例：\"等一下<#0.6#>我想想怎么跟你说比较好。\"",
            ])
        else:
            rules.append("6. 【禁止】在 text 中加入任何 <#...#> 停顿标记。")

        if allow_sfx:
            rules.extend([
                "",
                "【五、场景音效（sound_effects）】",
                "7. 日常对话填 \"none\"；仅在明确剧情场景选用：lofi_telephone（打电话/语音通话/对讲机）、spacious_echo（空旷房间回声）、auditorium_echo（大礼堂混响）、robotic（机械音/机器人）。",
            ])
        else:
            rules.append('7. sound_effects 固定输出 "none"。')

        if allow_prosody:
            rules.extend([
                "",
                "【六、韵律与微调参数（严格保护原声音色）】",
                "8. speed（语速，0.5~2.0，默认 1.0）：最多允许按情绪小幅微调语速（如撒娇/激动 1.05~1.15，安慰/耳语/低落 0.85~0.95），日常保持 1.0。",
                "9. pitch（音高/语调，默认 0）、vol（音量，默认 1.0）、modify_pitch / intensity / timbre（声音修饰，默认 0）：【重要】没有极特殊情况严禁修改音色与音高，这些字段必须保持默认值（pitch=0, vol=1.0, modify_pitch=0, intensity=0, timbre=0）。",
                "10. language_boost（语种增强，默认 \"auto\"）：若待朗读文本包含多种语言（如中英混杂/中日混杂等），一律设为 \"auto\"；若为单一语言且用户在上下文中明确要求特定语种/方言（如粤语/英语/日语/韩语），则选择对应值（\"Chinese,Yue\" / \"English\" / \"Japanese\" / \"Korean\"），否则保持 \"auto\"。",
            ])
        else:
            rules.append("8. speed=1.0, pitch=0, vol=1.0, language_boost=\"auto\", modify_pitch=0, intensity=0, timbre=0。")

        if custom_prompt:
            rules.append(f"\n【附加要求】{custom_prompt}")

        rules.append(
            '\n严格只输出一个合法 JSON 对象（不要 Markdown 代码块或任何解释），格式如下：\n'
            '{"can_speak": true, "text": "优化后的台词", "emotion": "auto", "sound_effects": "none", '
            '"speed": 1.0, "pitch": 0, "vol": 1.0, "language_boost": "auto", '
            '"modify_pitch": 0, "intensity": 0, "timbre": 0}'
        )

        recent_context = await self._get_recent_context(umo, ctx_cnt)
        user_msg = str(getattr(event, "message_str", "") or "")[:200]
        context_lines = [f"- {m['role']}: {m['content']}" for m in recent_context]
        context_block = (
            "【近期对话参考（仅用于判断情绪与朗读意图，切勿混入输出）】\n"
            + ("\n".join(context_lines) + "\n" if context_lines else "")
            + f"- 当前用户消息: {user_msg}\n"
            + f"- ai_forced_voice: {str(force_tts).lower()}\n\n"
        )

        try:
            resp = await self.context.llm_generate(
                chat_provider_id=llm_id,
                prompt=f"{context_block}请处理以下待朗读原文（记住：除不可朗读内容和语气/停顿标签外，一律保留原本的语言和原话，禁止翻译或改写）：\n{text}",
                system_prompt="\n".join(rules),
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

    def _sanitize_by_switches(self, text: str) -> str:
        if not self._cfg("llm_optimizer_settings", "allow_interjections", True):
            text = INTERJECTION_TAG_RE.sub("", text)
        else:
            # 将中文语气词统一规范为 MiniMax 实际识别的半角英文标签
            text = _ZH_INTERJECTION_RE.sub(
                lambda m: f"({_ZH_TO_EN_INTERJECTIONS[m.group(1)]})", text
            )
            text = _EN_FULLWIDTH_INTERJECTION_RE.sub(
                lambda m: f"({m.group(1).lower()})", text
            )
        if not self._cfg("llm_optimizer_settings", "allow_pauses", True):
            text = PAUSE_TAG_RE.sub("", text)
        return re.sub(r"\s+", " ", text).strip()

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
    ) -> str:
        p_cfg = getattr(tts_provider, "provider_config", {}) or {}
        api_base = str(
            p_cfg.get("api_base") or "https://api.openai.com/v1"
        ).rstrip("/")
        if api_base.endswith("/audio/speech"):
            endpoint = api_base
        else:
            endpoint = f"{api_base}/audio/speech"

        api_key = str(
            getattr(tts_provider, "chosen_api_key", "") or p_cfg.get("api_key", "")
        )
        model = str(
            (tts_provider.get_model() if hasattr(tts_provider, "get_model") else "")
            or p_cfg.get("model", "")
            or "speech-2.8-hd"
        )
        voice = str(
            getattr(tts_provider, "voice", "") or p_cfg.get("openai-tts-voice", "alloy")
        )

        payload: dict[str, Any] = {
            "model": model,
            "voice": voice,
            "input": text,
            "response_format": "wav",
        }
        if emotion and emotion in MINIMAX_EMOTIONS and emotion != "auto":
            payload["emotion"] = emotion
        if (
            sound_effect
            and sound_effect in MINIMAX_SOUND_EFFECTS
            and sound_effect != "none"
        ):
            payload["sound_effects"] = sound_effect

        if self._cfg("llm_optimizer_settings", "allow_prosody_control", True):
            speed = prosody.get("speed")
            if isinstance(speed, (int, float)) and 0.5 <= float(speed) <= 2.0:
                payload["speed"] = float(speed)

            pitch = prosody.get("pitch")
            if isinstance(pitch, (int, float)) and -12 <= int(pitch) <= 12 and int(pitch) != 0:
                payload["pitch"] = int(pitch)

            vol = prosody.get("vol")
            if isinstance(vol, (int, float)) and 0.0 < float(vol) <= 10.0 and float(vol) != 1.0:
                payload["vol"] = float(vol)

            lang = str(prosody.get("language_boost") or "").strip()
            if lang and lang.lower() != "auto":
                payload["language_boost"] = lang

            for mod_key in ("modify_pitch", "intensity", "timbre"):
                m_val = prosody.get(mod_key)
                if (
                    isinstance(m_val, (int, float))
                    and -100 <= int(m_val) <= 100
                    and int(m_val) != 0
                ):
                    payload[mod_key] = int(m_val)

        if self._is_debug():
            logger.info(
                f"[BetaTTS] 请求中转服务 {endpoint} | emotion={payload.get('emotion', 'auto')}, sfx={payload.get('sound_effects', 'none')}"
            )

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        if self._http_client is not None:
            resp = await self._http_client.post(endpoint, headers=headers, json=payload)
        else:
            async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
                resp = await client.post(endpoint, headers=headers, json=payload)
        resp.raise_for_status()
        if not resp.content:
            raise RuntimeError("MiniMax 中转返回空音频数据")

        content_type = resp.headers.get("content-type", "").lower()
        ext = "mp3" if "mpeg" in content_type or "mp3" in content_type else "wav"
        temp_dir = Path(get_astrbot_temp_path())
        temp_dir.mkdir(parents=True, exist_ok=True)
        out_path = temp_dir / f"beta_tts_{uuid.uuid4().hex[:12]}.{ext}"
        out_path.write_bytes(resp.content)
        return str(out_path)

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
