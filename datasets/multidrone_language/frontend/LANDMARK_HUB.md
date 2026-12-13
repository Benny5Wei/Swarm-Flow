# 地标自然语言解析与计划预览

原始语义指令就是训练标签，由服务端读取 `config/landmarks/citysample.json`，转换成普通数值航段。地标相关输入只使用现有自然语言指令，不再提供独立地标配置面板；场景、机数、出生点和安全确认仍沿用原采集表单。前端不生成执行路线、不调用图像识别，不把建筑 Actor 原点当飞行目标。

- 点击原有“预览计划”后，`/api/plan` 的 `instruction_resolution` 在原计划区域只读展示地标名称/ID、目标 NED XY、单机或队伍质心参考、机数/编队、相对地面高度和数值指令，同时保留航段、警告和朝向说明。没有指定编队时不编造队形；数值目标不是地标 Actor 原点，也不是绝对 Z。
- 正式提交仍走原 `/api/collections`，发送原句和服务端预览指纹；不把坐标、数值改写或客户端生成的计划替换成原始指令。
- 修改任务须重新解析；后端核对逐机出生点、目标身份、机数、编队、避障开启状态以及指纹，不接受客户端伪造计划。
- 预览不修改场景、机数、出生点、相机规格或安全确认，不启动飞行，也不宣称到达、任务成功或安全验证通过。旧面板预设、导出及浏览器待验证记录已移除；正式任务及审核记录仍由原服务端流程管理。
- 原四地标（长椅、圆顶报刊亭、邮箱、候车亭）支持既有3–6机、编队、接近返航、绕行与附近落地模板。
- 新原生试点 **SFE高楼开阔观察点**：3机三角编队、默认起飞16米、悬停5秒、返航落地；出生点 `[-140,37/40/43,4.5]`，观察点由服务端解析为 `[-75,100]`。当前不开放未经登记的机数/动作变体。
- 原生试点不依赖 `LMHubV1` 自定义物件布置，不把该环境“不匹配”误报为原生地图未加载；界面也不凭预设宣称航路或画面可视性已验证。
- 大拱门尚无确认的门洞接近坐标，不能执行；旧“钟楼”经实测是街钟，旧观察点已停用等待重新登记。

当前服务 collector v21。不要用旧工作区 runtime 覆盖部署代码。新试点证据及唯一采集 ID 见 `system/automation/native_route_check_20261101/README.md`；最终完成/质检以具体任务文件为准。

回归测试：

```bash
node --input-type=module --check < datasets/multidrone_language/frontend/app.js
node --test datasets/multidrone_language/service/tests/landmark_hub_frontend_test.cjs
node --test datasets/multidrone_language/service/tests/collection_form_test.cjs datasets/multidrone_language/service/tests/visual_capture_test.mjs
PYTHONPATH=datasets/multidrone_language/service .venv-airsim/bin/python -m unittest discover -s datasets/multidrone_language/service/tests -p 'test_*landmark*.py' -q
```

- 旧西侧点 `[-75,80]` 因实飞终段编队包络受阻已停用，不能将旧指令静默映射到新点。新点名义往返250米，安全验证仍以新任务完整QA为准。

- 高度直接写入自然语言指令，由服务端解析；不再提供独立高度选择控件。SFE已登记试点建议16米；8/10/12米直线几何受阻，14/16/18/20米通过此前静态Pawn筛查，但不是实飞认证。在线临时升高、减速、绕行仍由原控制器处理。

## 过时 RGB 前端功能

“纯 RGB 静态标记视觉 · 只读诊断”和“静态 RGB 观察任务 · 工程 pilot”的前端配置、草稿恢复和进度辅助逻辑已移除。`visual-capture.js` 仅保留历史样本复核所需的 `visualRetentionRequired`，避免改变 RGB 留存同意规则；服务端历史 RGB/API 兼容逻辑及独立视觉语义诊断页不变。

本次调整不修改采集执行、人工复核或测评页。回归测试使用离线数据或临时测试服务，不重启现有采集服务、不连接 UE、不执行真实采集。
