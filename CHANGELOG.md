# Changelog

## v1.2.1 (2026-12-17)

### 新增
- **情绪基调独立开关（`allow_emotion`）**：在「小模型决策与语音优化设置」中新增 `allow_emotion` 开关（默认开启），用于控制是否允许小模型自动选用 `happy`、`sad`、`angry`、`calm` 等情绪参数；关闭后不再注入情绪列表并固定保持 `auto`。

### 优化
- **提示词开关联动与防篡改约束**：
  - 第二步（上下文额外要求分析）按 `allow_emotion`、`allow_sound_effects`、`allow_prosody_control` 动态拼装，不再引导小模型去遵循已关闭的参数项。
  - 第四步拆分为「情绪基调 / 场景音效 / 声音数值参数」三个独立子块按开关拼接；关闭项不再暴露禁用枚举，明确告知禁止修改并保持默认值；全部关闭时合并为一句简洁默认说明。
  - 输出规则新增兜底声明，明确未启用/已关闭字段严禁修改，必须保持模板默认值。
- **翻译步骤合并至第三步**：移除独立的第六步，将多语言翻译与 `language_boost` 判定合并为第三步（按是否要求翻译二选一插入），全流程统一固定为第一步至第五步。
- **调试日志补齐**：开启 `log_prompt_detail` 时，控制台同步输出完整 `system_prompt` 与 `user_prompt`，便于排查提示词注入效果。

### 修复
- **底层参数双保险拦截**：`call_minimax_adapter` 补齐 `allow_emotion` 与 `allow_sound_effects` 校验，防止小模型偶发未遵循提示词时将已关闭的参数发往 MiniMax 中转服务。

---

## v1.2.0 (2026-12-14)

### 新增
- **多语言朗读（三级控制 & 单轮动态切换）**：
  - 新增 `tts_language`、`profile_languages`、`session_languages` 配置项与 `/beta_tts_lang [here|group|all] [语言|off|reset]` 管理员指令，优先级：**单轮工具指定 > 单窗口 > 所在分组 > 全局**。
  - 支持任意外语与方言，小模型自动完成口语化翻译并输出匹配的 `language_boost`（文字消息保持原文）；支持 `request_voice_reply(language=...)` 单轮临时切换语种。
  - 底层按 MiniMax 官方 40 种标准语种与模型代际做安全防呆校验，遇到方言或 `speech-02` / `01` 不支持的 `Persian`、`Filipino`、`Tamil` 时自动回退 `language_boost="auto"`。
- **小模型优化一键开关**：新增 `enable_optimizer` 配置项与 `/beta_tts_opt [on|off]` 管理员指令；关闭后跳过轻量小模型调用，仅执行本地字数上限拦截、代码块拦截与括号清洗后直接送交 TTS 合成。

### 修复
- 支持流式输出结束后（`STREAMING_FINISH`）使用汇总全文走一次小模型与 TTS，主动补发一条完整语音（自动跳过 Live 实时语音模式）。
- 修复去掉 `[voice]` 占位符时吞掉换行符 `\n`、导致 AstrBot 按空行分段回复失效的问题。
- 修复配置项 `minimax_model_hint` 在底层 `call_minimax_adapter` 中未透传生效的隐藏问题。
- 感谢 [@chenluQwQ](https://github.com/chenluQwQ) 提交 PR #1 与 PR #2 的贡献！

---

## v1.1.0 (2026-12-10)

### 新增
- 新增 `log_prompt_detail` 完整上下文与提示词日志开关。
- `_conf_schema.json` 补齐 `speech-2.6-turbo`、`speech-02-turbo`、`speech-01-hd`、`speech-01-turbo` 模型选项。

### 优化
- **架构重构**：拆分独立模块 `adapters.py`（平台能力规范与适配）与 `prompts.py`（模块化提示词流水线）。
- **MiniMax 分模型精准适配**：自动识别 `speech-2.8` / `2.6` / `02` / `01` 四个系列并下发对应提示词规范；为 `speech-02` / `01` 补充不支持语种约束与回退；补充停顿标记 `<#x#>` 位置约束。
- **错误详情透出**：优化 HTTP 非 2xx 异常处理，直接提取并打印服务端返回的 `status_code`、`error`、`status_msg` 等具体错误详情。
- 优化主动语音 `[voice]` 默认注入提示词，减少多余附加文本。

### 修复
- 修复 `speech-2.8` 误传 `whisper` / `fluent` / `neutral` 导致接口报 `status_code=2013` 的问题；非 `2.6` 模型收到 `whisper` 时自动安全降级为 `calm`。

---

## v1.0.0

### 新增
- 初始版本发布：支持 AstrBot 分组概率接管、`[voice]` 标记 / `request_voice_reply` 工具双触发、单次轻量 LLM 决策优化与 MiniMax TTS 合成发送。
