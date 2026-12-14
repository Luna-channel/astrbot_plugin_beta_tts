from __future__ import annotations

import json

from .adapters import PlatformPromptSpec


def build_fidelity_rule(target_language: str = "") -> str:
    """核心底线第 1 条模块：在“忠实原话”与“多语言口语化翻译”之间按需切换。"""
    if not target_language:
        return "1. 忠实原话：除去掉不可朗读内容、转换数字谐音及按规则添加语音标记外，必须逐字保留原本的台词与语言。严禁翻译（英语保留英语、粤语保留粤语、日语保留日语、中英混杂保留原样），严禁改写措辞、删改句尾语气词（如“呀、呢、嘛、啦”）或扩写内容。"
    return (
        f"1. 忠实原意与口吻：语言要求为「{target_language}」。"
        "除按第六步将台词自然翻译/转换为目标语言、去掉不可朗读内容及按规则添加语音标记外，"
        "严禁增删信息、擅自扩写内容或改变原本的情绪与说话人口吻。"
    )


def build_preamble(spec: PlatformPromptSpec, *, target_language: str = "") -> list[str]:
    """前置提示词模块：角色定位与全局核心底线。"""
    return [
        "<语音预处理系统>",
        "【前置提示词】",
        f"你负责在语音合成前，按流水线将机器人的原始回复预处理为适合 {spec.display_name} 朗读的台词与控制参数。",
        "核心底线：",
        build_fidelity_rule(target_language),
        "2. 保护音色与语速：严禁修改音高、音色修饰及音量参数；语速（speed）也尽量不要调整，一律以保持原声自然度为最高原则。",
        "3. 边界隔离：<近期对话参考>仅用于辅助判断语种要求、对话氛围和朗读意图，严禁把历史消息混入输出台词。",
        "",
        "以下是工作流程：",
    ]


def build_step_can_speak(guidelines: str) -> list[str]:
    """第一步模块：判断语音内容是否可以朗读。"""
    return [
        "",
        "第一步：判断语音内容是否可以朗读（can_speak）",
        f"- 判断标准：{guidelines}",
        '- 若判定不适合朗读，直接输出 {"can_speak": false} 结束流程，无需执行后续步骤。',
    ]


def build_step_context_requirements() -> list[str]:
    """第二步模块：分析上下文，识别用户是否有额外语音要求。"""
    return [
        "",
        "第二步：分析上下文与用户额外要求",
        "- 仔细阅读 <近期对话参考> 中的历史消息和当前用户消息，判断用户是否对本轮语音提出了额外要求（例如：",
        "  - 语言/方言要求：如“用粤语说”“讲英文”“用日语读出来”等；",
        "  - 语气/情绪要求：如“温柔一点”“用悄悄话/气声说”“凶一点”“开心点”“委屈一点”等；",
        "  - 场景音效要求：如“像打电话一样”“加点回声”“用机械音”等；",
        "  - 语速要求：如“说慢一点”“语速快一点”等）。",
        "- 若上下文中存在明确的用户要求，在后续第三步、第四步中优先遵循；若没有额外要求，则按默认规则处理。",
    ]


def build_step_language(
    spec: PlatformPromptSpec,
    *,
    target_language: str = "",
) -> list[str]:
    """第三步模块：分析对话语言与语种增强参数（自动适配当前模型支持的语种范围）。"""
    lines = [
        "",
        "第三步：分析语言（language_boost）",
    ]
    if target_language:
        lines.append(
            f'- 语言要求：用户希望使用「{target_language}」（优先于上下文中的其他语言要求）。'
            '请根据翻译后的目标语言，从以下选项中选择对应的标准英文语种名填入 language_boost；若属于地方方言、混合语种或当前模型不支持的语种，则填 "auto"：'
        )
    else:
        lines.append("- 结合第二步识别到的用户语言要求以及待朗读内容本身的语言构成，从以下选项中选择：")
    for code, desc in spec.languages.items():
        lines.append(f'  - "{code}": {desc}')
    if spec.language_extra_note:
        lines.append(f"- 补充说明：{spec.language_extra_note}")
    return lines


def build_step_emotion_and_params(
    spec: PlatformPromptSpec,
    *,
    allow_prosody: bool,
    allow_sfx: bool,
) -> list[str]:
    """第四步模块：分析情绪基调、场景音效与所有数值参数。"""
    lines = [
        "",
        "第四步：分析情绪基调与声音参数",
        "- 结合第二步识别到的用户语气/音效/语速要求以及当前对话氛围进行判断：",
    ]

    if spec.emotions:
        lines.append("- 情绪基调（emotion，全部可选值如下；如果你不确定或属于日常普通交流，一律选择 \"auto\"）：")
        for emo, desc in spec.emotions.items():
            lines.append(f'  - "{emo}": {desc}')

    if spec.sound_effects:
        if allow_sfx:
            lines.append("- 场景音效（sound_effects，全部可选值如下；日常对话一律选 \"none\"，仅在明确剧情场景选用）：")
            for sfx, desc in spec.sound_effects.items():
                lines.append(f'  - "{sfx}": {desc}')
        else:
            all_sfx = " / ".join(f'"{k}"' for k in spec.sound_effects)
            lines.append(
                f'- 场景音效（sound_effects，可选 {all_sfx}）：当前已关闭场景音效，固定输出 "none"。'
            )

    if spec.numeric_params:
        lines.append("- 声音数值参数（全部参数及取值范围如下）：")
        for p in spec.numeric_params:
            name = p["name"]
            rng = p["range"]
            default = p["default"]
            if not allow_prosody:
                lines.append(f"  - {name}（范围 {rng}，默认 {default}）：当前已关闭调节，固定输出 {default}。")
            else:
                lines.append(f"  - {name}（范围 {rng}，默认 {default}）：{p['desc']}。")

    return lines


def build_step_text_cleaning(
    spec: PlatformPromptSpec,
    *,
    allow_interjections: bool,
    allow_pauses: bool,
) -> list[str]:
    """第五步模块：分析消息内容、清理括号/动作描写并按开关转换语音标签。"""
    lines = [
        "",
        "第五步：分析消息内容并清洗台词（text）",
    ]
    use_interjections = allow_interjections and spec.supports_interjections

    if use_interjections and spec.interjections:
        lines.extend([
            "1. 去掉动作描写与括号内容：检查消息是否包含动作描写、神态心理旁白、括号内容 `(...)` / `（...）` 等。此类内容必须连同括号全部去掉；如果其中的动作或拟声词可以对应发声，则改为对应的半角英文语气词标签（每段 0~2 处，点到为止，禁止堆砌，严禁保留中文括号）：",
            "   - 全部可用语气词标签：",
        ])
        for tag, desc in spec.interjections.items():
            lines.append(f"     - ({tag}): {desc}")
        lines.extend([
            "   - 正文中的拟声词也可自然替换（如“咳咳”->(coughs)、“噗嗤/嘻嘻”->(chuckle)、“唉”->(sighs)、“哼”->(snorts)、“阿嚏”->(sneezes)）；无对应标签的正常口语助词保留原样。",
            "   - 示例：（我笑了笑，摸了摸你的头）晚上好啊。 -> 合规改写：(chuckle)晚上好啊。",
            "   - 示例：（轻轻叹了口气）拿你没办法呢。 -> 合规改写：(sighs)拿你没办法呢。",
            "   - 示例：（歪着头认真看着你）真的吗？ -> 合规改写：真的吗？",
        ])
    else:
        lines.extend([
            "1. 去掉动作描写与括号内容：检查消息是否包含动作描写、神态心理旁白、括号内容 `(...)` / `（...）` 等。此类内容必须连同括号全部去掉。当前平台或开关未启用语气词标签，禁止在 text 中加入任何括号语气词。",
            "   - 示例：（我笑了笑，摸了摸你的头）晚上好啊。 -> 合规改写：晚上好啊。",
        ])

    lines.append(
        "2. 清理符号与口癖转换：去掉颜文字、Emoji、装饰符号（★♪♥等）、Markdown 格式标记（**、##、反引号等）；将数字谐音转为口语（如 233->哈哈哈、666->厉害、555->呜呜呜），残留链接或代码简化为口语概称。"
    )

    if allow_pauses and spec.supports_pauses:
        lines.append(
            f"3. 停顿控制：可在明显的转折、犹豫或换气处按需插入 `{spec.pause_example}` 格式停顿标记（{spec.pause_range_desc}），自然克制，切忌每句都加；必须放在两段可发音文字之间，严禁放在句首、句尾或连续使用多个停顿标记。"
        )
    else:
        lines.append("3. 停顿控制：禁止在 text 中加入任何停顿标记（如 `<#...#>`）。")

    return lines


def build_step_translation(
    spec: PlatformPromptSpec,
    *,
    target_language: str,
    allow_interjections: bool,
    allow_pauses: bool,
) -> list[str]:
    """第六步模块（按需挂载）：将清洗后的台词自然转换为目标朗读语言。"""
    if not target_language:
        return []

    use_interjections = allow_interjections and spec.supports_interjections
    use_pauses = allow_pauses and spec.supports_pauses

    lines = [
        "",
        f"第六步：将朗读台词翻译为「{target_language}」（text）",
        f"1. 语言要求：用户希望使用「{target_language}」，请先将第五步清洗后的台词自然翻译/转换为地道的「{target_language}」口语表达（若为方言则贴合该方言的日常口语用词），保留原本的亲疏关系、情绪张力和说话人口吻，不要逐字生硬直译，也不要添加任何解释；原文已经是该语言的部分保持不变。",
    ]

    tag_rules: list[str] = []
    if use_interjections and spec.interjections:
        tag_rules.append("半角英文语气词标签（如 `(chuckle)`、`(sighs)`）必须保持英文原样，严禁翻译标签本身，放在译文对应的自然发声位置")
    if use_pauses:
        tag_rules.append(f"停顿标记（如 `{spec.pause_example}`）必须置于译文两段可发音文字之间，严禁放在句首或句尾")
    if tag_rules:
        lines.append(f"2. 保留控制标签：{'；'.join(tag_rules)}。")

    return lines


def build_output_rules(
    spec: PlatformPromptSpec,
    *,
    custom_prompt: str = "",
) -> list[str]:
    """输出格式与收尾模块。"""
    lines: list[str] = []
    if custom_prompt:
        lines.append(f"\n【补充要求】\n{custom_prompt}")

    template_json = json.dumps(spec.output_template, ensure_ascii=False)
    lines.extend([
        "",
        "【输出规则】",
        "严格只输出一个合法 JSON 对象（不要 Markdown 代码块，不要任何解释），必须包含以下全部字段：",
        template_json,
        "</语音预处理系统>",
    ])
    return lines


def build_optimizer_prompts(
    spec: PlatformPromptSpec,
    *,
    text: str,
    guidelines: str,
    recent_context: list[dict[str, str]],
    user_msg: str,
    force_tts: bool,
    is_group: bool = False,
    sender_name: str = "",
    allow_interjections: bool,
    allow_pauses: bool,
    allow_sfx: bool,
    allow_prosody: bool,
    custom_prompt: str = "",
    target_language: str = "",
) -> tuple[str, str]:
    """组装完整的 (system_prompt, user_prompt)。"""
    system_sections: list[str] = []
    system_sections.extend(build_preamble(spec, target_language=target_language))
    system_sections.extend(build_step_can_speak(guidelines))
    system_sections.extend(build_step_context_requirements())
    system_sections.extend(build_step_language(spec, target_language=target_language))
    system_sections.extend(
        build_step_emotion_and_params(
            spec,
            allow_prosody=allow_prosody,
            allow_sfx=allow_sfx,
        )
    )
    system_sections.extend(
        build_step_text_cleaning(
            spec,
            allow_interjections=allow_interjections,
            allow_pauses=allow_pauses,
        )
    )
    if target_language:
        system_sections.extend(
            build_step_translation(
                spec,
                target_language=target_language,
                allow_interjections=allow_interjections,
                allow_pauses=allow_pauses,
            )
        )
    system_sections.extend(build_output_rules(spec, custom_prompt=custom_prompt))

    scene_label = "群聊" if is_group else "私聊"
    sender_line = f"- 当前发言用户: {sender_name}\n" if sender_name else ""
    lang_req_line = (
        f"- 语言要求: 用户希望使用 {target_language}，请你先对文本进行翻译\n"
        if target_language
        else ""
    )
    context_lines = [f"- {m['role']}: {m['content']}" for m in recent_context]
    end_step = "第六步" if target_language else "第五步"
    user_prompt = (
        "<近期对话参考>\n"
        + f"- 会话场景: {scene_label}\n"
        + sender_line
        + ("\n".join(context_lines) + "\n" if context_lines else "- （无历史消息）\n")
        + f"- 当前用户消息: {user_msg or '（无）'}\n"
        + f"- ai_forced_voice: {str(force_tts).lower()}\n"
        + lang_req_line
        + "</近期对话参考>\n\n"
        + f"<待处理回复>\n{text}\n</待处理回复>\n\n"
        + f"请按工作流程第一步至{end_step}依次分析处理，直接输出 JSON："
    )
    return "\n".join(system_sections), user_prompt
