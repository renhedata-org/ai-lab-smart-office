# Smart Office AI Hub (`apps/office-monitor`)

面向本地海康威视 NVR（8 路 PoE 摄像机）的智能办公室人数统计与日常会议/对话纪要系统：纯 CPU `YOLO11s` 视觉统计 + `Silero VAD` 语音切分 + 外部 `FunASR-Nano` 语音识别 + 全程录音存储 + 本地 `vLLM` 总结，前端基于 [`@asharca/ui`](https://asharca.github.io/ui) 组件构建。

## 核心功能

- **实时人数统计与区域管理**：定时通过 NVR ISAPI 拉取各通道高清抓图，使用纯 CPU `YOLO11s (ONNX)` 统计在场人数，支持页面内重命名通道、勾选计入总人数、查看检测框与今日人数趋势图。
- **办公室对话识别与原声录音留存**：
  - 实时抽取选定通道子码流音轨，经滤波与固定增益后由 `Silero VAD` 切分有效人声，调用外部 `FunASR-Nano` 服务（`ASR_API_URL`，默认 `http://host.docker.internal:10095/transcribe`）识别中文对话。
  - 同时保存**每条对话对应的 WAV 原声切片**与**按 3 分钟分段滚动保存的 MP3 连续录音**（落盘在 `/data/recordings/`），支持在网页端直接播放、下载与重新识别。
- **今日历史回溯与 AI 总结**：支持按时间段回溯 NVR 今日历史录像音轨（生成 MP3 录音并转写）；基于本地 `vLLM` 生成结构化「今日聊了什么」总结与待办清单，并支持对话问答。
- **安全边界**：登录认证保护、`HTTPOnly` 签名 Cookie、所有凭据通过环境变量注入。

## 本地快速启动

1. 复制 `.env.example` 为 `.env` 并填写真实环境参数（`.env` 已被 `.gitignore` 忽略）：

```bash
cd apps/office-monitor
cp .env.example .env
# 编辑 .env 中的 NVR_HOST、NVR_PASS、APP_PASSWORD、ASR_API_URL、LLM_BASE_URL 等
```

2. 使用 Docker Compose 构建并启动：

```bash
docker compose up -d --build
```

3. 访问 `http://127.0.0.1:${APP_PORT:-18190}` 并使用 `APP_USERNAME` / `APP_PASSWORD` 登录。

## 部署到 Coolify（绑定 `https://office.rhdata.cn`）

1. 在 Coolify 中新建 **Application**，选择当前 Git 仓库（`renhedata/ai-lab-smart-office`），分支 `main`。
2. **Build Pack** 选择 `Dockerfile`：
   - **Base Directory**：`/apps/office-monitor`
   - **Dockerfile Location**：`Dockerfile`
   - **Port Exposes**：`8080`
3. **Domains** 填写：`https://office.rhdata.cn`
4. **Persistent Storage** 添加卷挂载：
   - Host/Volume 挂载到容器内 `/data`（用于持久化 `office_monitor.db`、`.session_secret` 与 `/data/recordings/` 音频文件）。
5. **Environment Variables** 配置（参考 `.env.example`）：
   - `NVR_HOST`、`NVR_USER`、`NVR_PASS`、`NVR_CHANNELS`
   - `APP_USERNAME`、`APP_PASSWORD`、`SESSION_SECRET`
   - `ASR_API_URL`（如 `http://host.docker.internal:10095/transcribe` 或宿主机内网地址）
   - `RECORDINGS_ENABLED=true`、`RECORDING_SEGMENT_SECONDS=180`、`RECORDING_SAVE_CLIPS=true`
   - `LLM_BASE_URL`、`LLM_MODEL`、`LLM_MAX_TOKENS=16384`
6. 点击 **Deploy**，等待 `/api/health` 健康检查通过后即可访问 `https://office.rhdata.cn`。
