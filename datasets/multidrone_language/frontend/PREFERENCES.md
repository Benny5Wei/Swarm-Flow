# 主题与中英文界面

## 使用

四个页面共用同一顶栏，顺序为「场景与采集、人工复核、数据与批量处理工作台、冻结 F/A 评测、账户设置、主题、界面语言」。主题和语言直接嵌入导航，不再单独占一栏：

| 页面 | 路由 |
| --- | --- |
| 场景与采集 | `/#collection` |
| 人工复核 | `/#review` |
| 数据与批量处理工作台 | `/workspace/` |
| 冻结 F/A 评测 | `/evaluation/` |
| 账户设置 | `/workspace/#accounts` |
| 登录 | `/login/` |

- 采集与复核使用原生链接和 hash 路由，支持直达、浏览器前进/后退；同页切换保留草稿。账户设置在所有页面均有入口。
- 必要解释放在对应标题或控件的悬停提示中；键盘聚焦也可查看，Escape 关闭，鼠标可移入提示。提示随语言切换，并适配模态窗口和窄屏。错误、状态和操作确认继续直接显示。
- **主题**：跟随系统、浅色、深色。默认跟随操作系统；显式选择浅色或深色后不再随系统改变。
- **语言**：中文、English。默认中文。导航、表单标签、按钮、常见状态、确认提示和图表标注随界面切换。
- 切换即时生效，不刷新页面、不重建表单。未保存指令、筛选、复核批注、评测草稿及登录输入不因切换丢失；安全确认不会因语言切换被重新授予。
- 本浏览器同源页面使用 `localStorage["colab.console.preferences.v1"]` 保存 `{theme, language}`；刷新、跨页面和其他已打开标签页会同步。此偏好不上传服务器、不绑定账号、不跨设备同步。清除该键恢复默认。
- 浏览器禁用存储时仍可切换当前页面，并显示无法持久保存的提示。损坏或不支持的配置回退到默认值，不阻止页面启动。
- 主题覆盖表单、面板、表格、复核弹窗、空间轨迹与高度曲线。视频、相机画面和原始媒体不会被反色处理；不存在亮度改变后的“证据”。

## 语言边界

这是**界面语言切换**，不是新增英文飞行指令解析器。已有中文任务指令、400 项指令目录、用户填写的名称/标签/批注/时间标记、用户名、ID、JSON、日志和审计证据保留原文，导出和请求参数也不做翻译。已知服务状态有对应英文；未识别的后端错误或原始诊断保留原文，不猜测或覆盖证据。

偏好模块不发起 HTTP 请求，不启动/停止采集或测评，不改变权限、冻结用例、质量门或人工审核结果。

## 实现与维护

- `shared/preferences.js` 在四个页面的 `<head>` 同步执行，在首次绘制前设置 `html[data-theme]`、`lang`、`color-scheme`。`shared/preferences.css` 最后加载，覆盖当前页面样式。
- 翻译词典使用确切 UI 文案与带 `{0}` 占位符的锚定模板。已绑定原文保存在 WeakMap 中，切回中文不依赖英文反向猜测。MutationObserver 处理后续 UI 更新，不轮询、不替换表单节点、不读写输入值。新增 UI 文案需补充词典和测试。
- 用户内容节点使用 `translate="no"` / `data-no-i18n` 或 `shared/core.js` 的 `raw(node)`；混合节点应将界面提示和用户值分开放置。`pre`、`code`、`textarea` 的正文默认不翻译。不要将用户原文添加到 UI 词典。
- 原生 `confirm` / `prompt` 和 Canvas 文本使用 `uiText()`；Canvas 配色使用 `chartColor()` / `chartPalette()`。订阅 `console-preferences` 事件进行重绘，组件销毁时移除对应监听。
- 静态说明使用 `data-help`，动态节点使用 `help(node, description)`；共享提示由偏好模块挂载，提示文本也须加入词典。
- 原生 select 的 option 始终保留原始 value；不得以翻译后的 label 作为 API 参数。
- 设置脚本、样式属于公开静态资源，启用账号后登录页也能读取。服务仍只监听 loopback；没有新增外部翻译服务或前端依赖。

## 验证

在仓库根目录运行：

```bash
node --test datasets/multidrone_language/service/tests/preferences_test.cjs
PYTHONDONTWRITEBYTECODE=1 .venv-airsim/bin/python datasets/multidrone_language/service/tests/preferences_browser_smoke.py
```

浏览器测试仅使用临时 ConsoleFixture，禁止全部 HTTP 写请求，覆盖四页、持久化、系统主题/显式覆盖、跨标签页、动态文案、原始内容、草稿/焦点、确认框、Canvas 重绘及 430px 布局；不进行实飞或生产审批。既有工作台/评测回归使用临时合成数据和 FakeAdapter，不能当成真实策略评测结果。

当前发布仍通过精确哈希兼容性清单验证冻结目录，未放宽源文件检查。测试和发布证据在 `system/validation/console-preferences-20261024/`，回滚快照在 `system/releases/console-preferences-20261024-121901/`。

本次导航和提示验证：`system/validation/console-navigation-20261024-182842`；源码备份：`system/releases/console-navigation-20261024-182842`。
