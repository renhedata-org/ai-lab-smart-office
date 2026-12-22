# Smart Office AI Hub (`apps/office-monitor`)

面向本地海康威视 NVR（8 路 PoE 摄像机）的智能办公室人数统计与日常会议/对话纪要系统：`YOLO11s` 视觉统计 + `Silero VAD` 语音切分 + 外部 `FunASR-Nano` 语音识别 + 全程录音存储 + 本地 `vLLM` 总结，前端基于 [`@asharca/ui`](https://asharca.github.io/ui) 组件构建。有 NVIDIA GPU 时，视觉模型推理与视频解码/转码自动使用 GPU；没有 GPU 时自动回退到 CPU。

## 核心功能

- **实时人数统计与区域管理**：定时通过 NVR ISAPI 拉取各通道 1920×1080 抓图（`SNAPSHOT_WIDTH` / `SNAPSHOT_HEIGHT`），使用 `YOLO11s (ONNX Runtime)` 统计在场人数，支持页面内重命名通道、勾选计入总人数、查看检测框与今日人数趋势图。
  - **忽略区域**：可在通道画面上绘制多边形（每通道最多 20 个），检测框中心落在区域内的目标（如被误识别为人的复印机、椅子、柜子）不计入人数。
  - **单通道最低置信度**：每个通道可单独设置最低置信度（0.05–0.95），未设置时使用全局 `YOLO_CONF`（默认 0.35）。修改忽略区域或置信度后，当前画面会立即按新设置重新统计。
  - 每个通道的人数取最近 3 次采样的中位数，避免单帧误检或漏检造成总人数跳动；某通道抓图失败时，短时间内沿用其上次人数，超过 3 个采样周期则按 0 计并显示错误。
- **办公室对话识别与原声录音留存**：
  - 实时抽取选定通道子码流音轨，经滤波与固定增益后由 `Silero VAD` 切分有效人声，调用外部 `FunASR-Nano` 服务（`ASR_API_URL`，默认 `http://host.docker.internal:10095/transcribe`）识别中文对话。
  - 摄像机仅支持 8 kHz G.711 音频（电话音质，约 3.4 kHz 带宽），这决定了识别准确率的上限：离麦克风较远、多人同时说话或背景噪声较大时，转写难免出错。
  - 每条转写都由本地 `SenseVoice` 独立识别一次并比对，得出**可信度**：两者差异很大的标记为「存疑」，在 AI 总结中降权或忽略，对话页可一键隐藏。
  - 开放办公区多个摄像机常同时拾取同一句话：时间相近且内容相似的转写只保留音量最大的一条。
  - 同时保存**每条对话对应的 WAV 原声切片**与**按 3 分钟分段滚动保存的 MP3 连续录音**（落盘在 `/data/recordings/`），支持在网页端直接播放、下载与重新识别。
- **今日历史回溯与 AI 总结**：支持按时间段回溯 NVR 今日历史录像音轨（生成 MP3 录音并转写）；基于本地 `vLLM` 生成结构化「今日聊了什么」总结与待办清单，并支持对话问答。对话较多时自动分段整理再合并，覆盖全天内容。
- **视觉安全预警与 Bark / Webhook 推送**：
  - 常驻拉取 8 路摄像机子码流（`768×432`，默认 `SAFETY_FPS=5`，设有桌面守护区的通道为 `SAFETY_DESK_FPS=12`），自动检测：
    - **明火/烟雾**（`fire_smoke_yolox_tiny.onnx`）：候选区域放大后再识别一次取平均分，且区域内画面必须持续变化，反光地面、橙色物品等静止目标不会告警。同一处持续起火只告警一次，10 分钟后仍在持续或面积翻倍时再次提醒。
    - **人员跌倒**（`yolo11s-pose.onnx`）。
    - **D2 奖杯/奖牌展示架异常**：比较局部结构而非亮度，并为不同灯光分别记录基线；物品缺失或倾倒持续 6 秒后告警。
    - **桌面物品跌落**：物体从桌面加速下落，且落点出现新的静止物体才告警。画面中过小或与地面颜色接近的物品可能漏检。
  - 检测算法升级后，旧的置信度与灵敏度设置会自动恢复为新默认值，守护区、屏蔽区与推送配置保留不变。
  - 支持在前端「安全预警」页绘制每通道**奖杯架/桌面守护区**与**防火屏蔽区**（排除鱼池、暖色灯具、消防栓箱、水汽等固定误报源），并查看抓图、一键跳转对应时间点回放录像。
  - 支持 **Bark（iOS API V2 `POST /push`）** 与**通用 JSON Webhook** 推送，火情/跌倒默认触发 iOS 重要警告（`level: critical`）；配置 `PUBLIC_BASE_URL` 后推送自动附带点击跳转链接与 HMAC 签名的告警抓图预览。
- **安全边界**：登录认证保护、`HTTPOnly` 签名 Cookie、所有凭据（含 Bark Device Key / Webhook Secret）通过环境变量或本地数据库配置，切勿提交到代码仓库。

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

   `docker-compose.yml` 默认为容器预留宿主机第 2 块 GPU（物理编号 `1`）。宿主机没有 NVIDIA GPU 或未安装 NVIDIA Container Toolkit 时，请删除其中的 `deploy:` 段落再启动，应用会自动使用 CPU。

3. 访问 `http://127.0.0.1:${APP_PORT:-18190}` 并使用 `APP_USERNAME` / `APP_PASSWORD` 登录。

## GPU 加速

- `INFERENCE_DEVICE=auto`（默认）：启动时检测 GPU。YOLO 人数统计、人脸检测/识别、衣着 Re-ID 使用 CUDA 推理；摄像机视频（大门分析、实时预览、历史回放）使用 NVDEC 硬件解码，预览/回放转码使用 NVENC 硬件编码。任一环节不可用时，该环节自动回退到 CPU，不影响功能。
- `INFERENCE_DEVICE=cpu`：始终使用 CPU；`INFERENCE_DEVICE=cuda`：要求使用 GPU，不可用时在日志中报错并回退 CPU。
- `CUDA_DEVICE_ID`：容器内可见 GPU 的序号。容器只挂载一块 GPU 时保持 `0` 即可。
- 当前实际使用的设备可在 `/api/dashboard` 的 `system.inference_provider`（`cuda` / `cpu` / `mixed`）、`system.ffmpeg_nvdec`、`system.ffmpeg_nvenc` 中查看，启动日志中也会逐项打印。
- 语音 VAD 很轻量，始终在 CPU 上运行；纯音频的录音与转写流程不使用 GPU。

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
7. （可选）启用 GPU 加速：宿主机需已安装 NVIDIA 驱动与 NVIDIA Container Toolkit。在应用的 **Advanced → GPU** 中开启 GPU，驱动选 `nvidia`，**Device IDs** 填 `1`（只挂载宿主机第 2 块 GPU），Capabilities 需包含 `gpu,compute,utility,video`（`video` 用于硬件解码/编码）；或在 **Custom Docker Options** 中填写 `--gpus device=1`。保存后重新部署。未开启 GPU 时应用自动使用 CPU。
