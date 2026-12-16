# 在 PyCharm 里走两遍售后问答

在项目根目录的终端运行下面三行，然后打开 [客服工作台](http://127.0.0.1:8010/)。这个例子用本地向量模型查真实手册，用 Mock 摘取原句模拟生成。浏览器中的“查看回答引用的手册原文”可以展开。

```powershell
$env:AGENT_LLM_PROVIDER="mock"
$env:AGENT_ROUTING_MODE="rules"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8010
```

## 第一遍　用户换表带，客服给出能核对的步骤

输入 **“换手环表带时，扁平按钮应该向哪个方向滑动？”**

1. 页面把问题发给 `POST /v1/chat`。`app/main.py:794 → chat()` 分配会话编号，读这个会话的历史，规则路由选择查手册，把原问题交给 `app/services/chat_service.py:146 → answer_question()`。
2. `app/hybrid_retriever.py:21 → build_candidates()` 把“手环”定位到健身追踪器手册。字面召回找“扁平”“按钮”“滑动”等短语，向量召回找意思相近的片段。一个片段在不同榜单命中时，按同一个 `chunk_id` 累加倒数排名分。同一句查询只搜一次。这次最终送入上下文的前三条依次为 `fitness_tracker_0013`、`fitness_tracker_0014`、`fitness_tracker_0055`。
3. `app/context_builder.py:284 → build_context_package()` 把选中片段的编号、正文和配图整理给生成端。`app/prompt_builder.py:104 → build_prompt_package()` 预留输出空间，按剩余额度放入历史。这一轮没有旧对话。
4. 生成端给出“松开卡扣，将扁平按钮向表带方向滑动”。`app/evidence.py:24 → verify_steps()` 逐项核对编号与原句，只接受这次实际放进 Prompt 的文字。`app/agent_policy.py:192 → review_evidence()` 放行。页面能展开 `fitness_tracker_0013` 的原文。接口还返回配图编号 `Manual16_10`，本地缺少这张原图，因此这一条只展示文字。完整的候选清单叫 `references`，支持回答步骤的条目叫 `citations`。
5. **接着在同一个会话发“另一侧重复什么操作？”** 这次 `app/memory.py:57 → select_topic()` 从上轮得到产品“健身追踪器”。原问和补全上下文的查询分别召回，再合并榜单。实测引用变为 `fitness_tracker_0014`，页面显示“4. 另一侧重复操作。”这次对应的 `Manual16_11.jpg` 在本地，页面可展示原图。开启 `AGENT_QUERY_REWRITE_ENABLED` 并接真实模型后，追问还会尝试 LLM 改写。原问继续参与检索，Python 补回遗漏的型号或否定约束。

## 第二遍　用户要一个手册没有的日期，客服建单

输入 **“我的相机下一版固件的具体发布日期是哪天？”**

1. 请求也走 `chat() → answer_question()`。当前问题明确提到了相机，切换到相机资料。检索依然找到了内容，前三条为 `camera_0025`、`camera_0008`、`camera_0026`。
2. 这些内容无法给出发布日期。这次 Mock 返回没有可引用步骤。真实模型如果给出不存在的编号，或把手册中另一处的文字冒充当前片段原文，也会在 `verify_steps()` 得到空列表。
3. `review_evidence()` 把动作改成 `handoff_to_human`，原因是 `insufficient_knowledge_evidence`。`app/main.py:794 → chat()` 调用 `app/support_store.py:100 → create_ticket()`，写入一张优先级为 `normal`、状态为 `open` 的工单。用户看到转人工原因与本次生成的工单号，客服能在队列里接手。查询工单是客服后续操作。

## 长对话可以复查什么

普通回复和 SSE 流式回复都在成功结束前保存一轮问答。`app/conversation_store.py:168 → append_turn()` 默认保留最近 6 轮原文，在同一次 SQLite 事务内把更早的用户描述摘录成短摘要，并保存当时的设备状态。下次请求取出这份旧状态，依次读近期用户消息和当前问题，因此用户纠正的型号优先。摘要由 Python 提取。

12 轮离线回放交替使用两个接口。第 9 轮时，第 1 轮已经移出原文窗口，生成 Prompt 里仍有 `DCB107`。第 10 轮用户纠正为 `DCB112`，第 11 轮换到手环，电钻型号随即移出当前 Prompt。为触发压缩，这次手动把历史预算设为 192，应用默认是 512。在同一批问题、相同证据和生成指令下，直接放最近 6 轮原文累计估算 89,395 个输入 Token，分层装配估算 87,560 个，减少约 2.1%。两种算法都关闭模型改写，摘要也没有模型开销。这个数字度量本次文本输入估算。

## 怎样复跑简历上的数字

在同一个终端运行以下命令。第一条打印原版基线与本轮结果，并在 `artifacts/evaluation/evidence.json` 留下每题的排名、引用和处理动作。第二条验证跨接口记忆、错误引用与两个用户场景。

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_evidence
.\.venv\Scripts\python.exe -m scripts.test_grounded_chat
```

| 固定评测 | 原版 7a0ad9a | 本次 |
| --- | ---: | ---: |
| 20 道有答案题，目标片段出现在最终上下文前三条 | 17/20 | 20/20 |
| 同 20 题，第一个正确片段的倒数排名均值 MRR@20 | 0.800 | 0.825 |
| 10 道无答案题，业务仍放行（Mock） | 10/10 | 1/10 |
| 20 道有答案题，业务却转人工（Mock） | 0/20 | 8/20 |
| 原仓库产品范围与参考图回归 | 55/56 | 56/56 |

30 题含 8 道普通咨询、6 道型号题、6 道多轮题和 10 道无依据题。Hit@3 和 MRR@20 使用真实本地检索，每题用预先标注的片段 ID 判定。后两项按最终业务动作判定。原版 Mock 返回占位文字，当前 Mock 按字面重合摘取原句，生成侧的对比只能反映离线业务行为。问“杭州门店的 DCB107 实时库存”仍可能拿到一条真实的充电器说明，引文出处正确，内容却答非所问。面试时可以用这道题解释引用核查的边界。接入真实模型后可用 `--live` 单独评估实际模型。

原有能力包括三档路由、视觉预分析和工单流转。本轮由 Codex 实现双查询与 RRF、分层记忆、引用核查和上述回放。个人复跑时，记下自己核对的片段、失败例和做过的改动，简历可据此描述个人贡献。
