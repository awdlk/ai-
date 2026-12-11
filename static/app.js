"use strict";

// DOM 引用集中保存，渲染函数复用它们，HTML 的 ID 因此也是脚本的绑定约定。
const byId = (id) => document.getElementById(id);
const ui = {
  chat: document.querySelector(".chat"),
  sidebar: document.querySelector(".sidebar"),
  mode: byId("mode-badge"),
  modeLabel: byId("mode-label"),
  modelLabel: byId("model-label"),
  strategyControl: byId("strategy-control"),
  strategy: byId("strategy"),
  examples: byId("example-list"),
  tools: byId("tool-list"),
  conversationTitle: byId("conversation-title"),
  conversation: byId("conversation"),
  welcome: byId("welcome"),
  chatScroll: byId("chat-scroll"),
  status: byId("reply-status"),
  textarea: byId("message"),
  form: byId("composer"),
  send: byId("send-message"),
  connectionError: byId("connection-error"),
  connectionErrorText: byId("connection-error-text"),
  retryConfig: byId("retry-config"),
  tracePanel: byId("trace-panel"),
  traceToggle: byId("trace-toggle"),
  traceClose: byId("trace-close"),
  traceBackdrop: byId("trace-backdrop"),
  traceCount: byId("trace-count"),
  traceBody: byId("trace-body"),
};

// 阈值与 CSS 保持一致，只有面板以抽屉显示时才需要模态行为和焦点管理。
const drawerLayout = window.matchMedia("(max-width: 1100px)");
const toolGlyphs = { get_current_time: "clock", calculate: "calc" };
// 当前会话存放在页面内存中。每轮与查看中的轨迹分别记录，方便回看早先的工具调用。
const state = {
  config: null,
  turns: [],
  selectedTurn: null,
  request: null,
  restoreFocus: null,
};

// 所有动态内容先作为文本写入，避免把用户输入、模型回答或工具返回值当成 HTML 执行。
function element(tag, className, content) {
  const node = document.createElement(tag);
  node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

// 图标仅补充视觉含义，控件本身已有可读名称，屏幕阅读器可以忽略图标。
function glyph(name) {
  const icon = element("span", "glyph glyph-" + name);
  icon.setAttribute("aria-hidden", "true");
  return icon;
}

// 已知工具使用特定图标，新注册的工具仍可用通用图标展示。
function toolIcon(name, small = false) {
  const icon = element("span", "tool-icon" + (small ? " tool-icon-small" : ""));
  icon.dataset.tool = name;
  icon.append(glyph(Object.hasOwn(toolGlyphs, name) ? toolGlyphs[name] : "flow"));
  return icon;
}

// 使用与静态页面一致的四块图形结构，让 CSS 可复用同一种标记。
function agentMark() {
  const node = element("span", "agent-mark");
  node.setAttribute("aria-hidden", "true");
  node.append(...Array.from({ length: 4 }, () => document.createElement("i")));
  return node;
}

// 文案给用户读，数据属性给样式读，状态无需依赖颜色才能辨认。
function mode(modeName, modelName) {
  const labels = { demo: "演示模式", live: "LLM 模式", error: "服务未连接", loading: "连接中" };
  ui.mode.dataset.mode = modeName;
  ui.modeLabel.textContent = labels[modeName] || labels.error;
  ui.mode.title = modelName || ui.modeLabel.textContent;
  ui.modelLabel.textContent = modelName || "";
}

function renderConfig(config) {
  mode(config.mode, config.model);
  // 网页只展示面向交互的两种策略。名称和默认值来自后端，基线策略仅在 API 使用。
  const options = [];
  for (const name of ["dynamic", "rag"]) {
    const label = config.strategies?.[name];
    if (typeof label !== "string" || !label.trim()) continue;
    const option = element("option", "", label);
    option.value = name;
    options.push(option);
  }
  ui.strategy.replaceChildren(...options);
  ui.strategyControl.hidden = options.length === 0;
  if (options.some(({ value }) => value === config.default_strategy)) {
    ui.strategy.value = config.default_strategy;
  }

  // 重新加载配置时替换旧节点，避免重复出现工具和示例。
  ui.tools.replaceChildren();
  for (const tool of config.tools) {
    const details = element("details", "sidebar-tool");
    const summary = element("summary", "");
    summary.append(toolIcon(tool.name, true), element("span", "", tool.label), glyph("chevron"));
    details.append(summary, element("p", "", tool.description));
    ui.tools.append(details);
  }

  // 示例卡片复用普通提交流程，适用同样的会话历史和发送限制。
  ui.examples.replaceChildren();
  for (const example of config.examples) {
    const card = element("button", "example-card");
    const iconName = example.tools.length === 1 ? example.tools[0] : "chain";
    card.type = "button";
    card.append(
      toolIcon(iconName),
      glyph("arrow"),
      element("span", "example-title", example.title),
      element("span", "example-prompt", example.prompt),
    );
    card.addEventListener("click", () => submitTurn(example.prompt));
    ui.examples.append(card);
  }
}

// 启用条件集中在这里，首次加载、错误重试和请求结束的控件状态保持一致。
function setComposerState() {
  ui.send.disabled = !state.config || Boolean(state.request) || !ui.textarea.value.trim();
  ui.strategy.disabled = !state.config || Boolean(state.request);
}

// 先恢复自然高度再测量，输入减少时也能收缩，高度上限给消息区保留空间。
function resizeComposer() {
  ui.textarea.style.height = "auto";
  ui.textarea.style.height = Math.min(ui.textarea.scrollHeight, 168) + "px";
  setComposerState();
}

// 同源配置接口决定能否开始对话。重连请求读取新配置，避免使用旧模式或工具列表。
async function loadConfig() {
  mode("loading");
  ui.connectionError.hidden = true;
  try {
    const response = await fetch("/api/config", { cache: "no-store" });
    if (!response.ok) throw new Error("配置请求失败");
    const config = await response.json();
    renderConfig(config);
    state.config = config;
  } catch {
    state.config = null;
    mode("error");
    ui.connectionErrorText.textContent = "无法连接智能体服务。";
    ui.connectionError.hidden = false;
  }
  setComposerState();
}

// 滚动消息容器，输入区和页头继续可见。
function scrollToNewest() {
  ui.chatScroll.scrollTop = ui.chatScroll.scrollHeight;
}

function messageNode(role, text, status) {
  const node = element("article", "message message-" + role + " message-" + status);
  const avatar = element("span", "message-avatar");
  avatar.setAttribute("aria-hidden", "true");
  avatar.append(role === "assistant" ? agentMark() : "我");
  const content = element("div", "message-content");
  const heading = element("h3", "message-heading", role === "assistant" ? "智能体" : "你");
  const body = element("p", "message-text");
  // 仅将成功回复中的简单加粗标记转换为 strong 节点，其余内容保持文本。
  if (role === "assistant" && status === "success") {
    for (const segment of text.split(/(\*\*[^*\n]+\*\*)/u)) {
      body.append(segment.startsWith("**") && segment.endsWith("**") && segment.length > 4
        ? element("strong", "", segment.slice(2, -2))
        : document.createTextNode(segment));
    }
  } else {
    body.textContent = text;
  }
  content.append(heading, body);
  node.append(avatar, content);
  return { node, content };
}

// 只在有引用或发生历史裁剪时显示补充信息，普通回复不需要空板块。
function renderReplyContext(container, turn) {
  if (!turn.sources.length && !turn.historyDropped) return;
  const context = element("div", "reply-context");
  if (turn.sources.length) {
    const list = element("ul", "reply-sources");
    for (const source of turn.sources) {
      const entry = element("li", "");
      entry.append(element("span", "", source.title), element("code", "", source.id));
      list.append(entry);
    }
    context.append(element("h4", "", "引用来源"), list);
  }
  if (turn.historyDropped) {
    context.append(element("p", "reply-history", "因上下文预算省略了 " + turn.historyDropped + " 轮较早的对话。"));
  }
  container.append(context);
}

// 根据会话状态重建消息区，空会话回到示例页，每轮统一渲染一问一答。
function renderConversation() {
  const hasTurns = state.turns.length > 0;
  ui.conversation.hidden = !hasTurns;
  ui.welcome.hidden = hasTurns;
  ui.conversationTitle.textContent = hasTurns ? state.turns[0].message : "当前对话";
  ui.conversation.replaceChildren();

  for (const [index, turn] of state.turns.entries()) {
    const question = messageNode("user", turn.message, "success");
    ui.conversation.append(question.node);
    const reply = messageNode("assistant", turn.answer, turn.status);
    if (turn.status === "success") renderReplyContext(reply.content, turn);
    // 有步骤才提供回看入口。仅末轮失败可重试，保留后续历史的既定顺序。
    if (turn.status !== "loading") {
      const actions = element("div", "message-actions");
      if (turn.steps.length > 0) {
        const traceButton = element("button", "action-link");
        traceButton.type = "button";
        traceButton.dataset.turn = String(index);
        traceButton.setAttribute("aria-controls", "trace-body");
        traceButton.setAttribute("aria-pressed", String(turn === state.selectedTurn));
        traceButton.append(glyph("flow"), turn.steps.length + " 次工具调用");
        traceButton.addEventListener("click", () => {
          selectTurn(turn);
          openTrace(traceButton);
        });
        actions.append(traceButton);
      }
      if (turn.status === "error" && index === state.turns.length - 1) {
        const retry = element("button", "action-link", "重试");
        retry.type = "button";
        retry.addEventListener("click", () => runTurn(turn));
        actions.append(retry);
      }
      if (actions.childElementCount) reply.content.append(actions);
    }
    ui.conversation.append(reply.node);
  }
}

// 更新选中轮次和可访问的按下状态，聊天按钮与右侧轨迹面板保持对应。
function selectTurn(turn) {
  state.selectedTurn = turn;
  for (const button of ui.conversation.querySelectorAll("[data-turn]")) {
    button.setAttribute("aria-pressed", String(state.turns[Number(button.dataset.turn)] === turn));
  }
  renderTrace();
}

// 多种空状态共用一套容器，传入不同文案区分等待、处理中和没有工具调用。
function emptyTrace(title, description) {
  const card = element("div", "trace-empty");
  const illustration = element("div", "trace-illustration");
  illustration.setAttribute("aria-hidden", "true");
  illustration.append(toolIcon("get_current_time"), element("span", "trace-connector"), toolIcon("calculate"));
  card.append(illustration, element("strong", "", title), element("p", "", description));
  return card;
}

// 按执行顺序展示工具轨迹。友好名称来自注册表，原始工具名便于对照 API。
function renderStep(step, index) {
  const tool = state.config?.tools.find(({ name }) => name === step.name);
  const item = element("li", "trace-step");
  const details = element("details", "step-box");
  details.open = true;
  const summary = document.createElement("summary");
  const label = element("span", "step-label");
  label.append(element("strong", "", (index + 1) + ". " + (tool?.label || step.name)), element("code", "", step.name));
  const statusLabel = element("span", "step-status", step.status === "success" ? "成功" : "失败");
  statusLabel.dataset.status = step.status;
  summary.append(toolIcon(step.name), label, statusLabel, glyph("chevron"));
  const data = element("div", "step-data");
  // 缩进后的 JSON 便于逐字段对照调用参数和返回值，原始内容仍按文本展示。
  data.append(
    element("h3", "", "调用参数"),
    element("pre", "", JSON.stringify(step.arguments, null, 2)),
    element("h3", "", "工具返回"),
    element("pre", "", JSON.stringify(step.result, null, 2)),
  );
  details.append(summary, data);
  item.append(details);
  return item;
}

// 每次都从选中轮次生成面板，防止空记录或加载状态下残留上一轮的步骤。
function renderTrace() {
  ui.traceBody.replaceChildren();
  const turn = state.selectedTurn;
  if (!turn) {
    ui.traceCount.textContent = "暂无调用";
    ui.traceBody.append(emptyTrace("等待工具调用", "试试组合任务，逐步查看调用参数和返回结果。"));
    return;
  }
  if (turn.status === "loading") {
    ui.traceCount.textContent = "处理中";
    ui.traceBody.append(emptyTrace("智能体正在处理", "这一轮的调用记录会在回复后显示。"));
    return;
  }
  if (!turn.steps.length) {
    ui.traceCount.textContent = "0 次调用";
    ui.traceBody.append(emptyTrace("本轮没有工具调用", "带有时间查询或计算的请求可能使用工具。"));
    return;
  }
  ui.traceCount.textContent = turn.steps.length + " 次调用";
  const question = element("p", "trace-selection", turn.message);
  question.title = turn.message;
  const list = element("ol", "trace-list");
  list.append(...turn.steps.map(renderStep));
  ui.traceBody.append(question, list);
}

// 抽屉打开时把背景移出交互范围。宽屏面板常驻，因此不需要声明为对话框。
function setDrawer(open) {
  const active = open && drawerLayout.matches;
  ui.tracePanel.dataset.open = String(active);
  ui.traceToggle.setAttribute("aria-expanded", String(active));
  ui.traceBackdrop.hidden = !active;
  ui.chat.inert = active;
  ui.sidebar.inert = active;
  if (drawerLayout.matches) {
    ui.tracePanel.setAttribute("role", "dialog");
    if (active) {
      ui.tracePanel.setAttribute("aria-modal", "true");
      ui.tracePanel.removeAttribute("aria-hidden");
    } else {
      ui.tracePanel.setAttribute("aria-hidden", "true");
      ui.tracePanel.removeAttribute("aria-modal");
    }
  } else {
    ui.tracePanel.removeAttribute("role");
    ui.tracePanel.removeAttribute("aria-hidden");
    ui.tracePanel.removeAttribute("aria-modal");
  }
}

// 记录打开抽屉的控件，关闭后回到同一个位置继续键盘操作。
function openTrace(trigger) {
  if (!drawerLayout.matches) return;
  state.restoreFocus = trigger;
  setDrawer(true);
  ui.traceClose.focus();
}

function closeTrace(restoreFocus = true) {
  if (restoreFocus && ui.tracePanel.dataset.open === "true") {
    ui.chat.inert = false;
    ui.sidebar.inert = false;
    // 消息重新渲染后原控件可能已经移除，此时把焦点交回顶栏入口。
    const trigger = state.restoreFocus?.isConnected ? state.restoreFocus : ui.traceToggle;
    trigger.focus();
  }
  setDrawer(false);
  state.restoreFocus = null;
}

// 只取当前轮之前最近十组成功问答，保持角色交替并配合服务端消息长度约束。
function historyFor(turn) {
  return state.turns.slice(0, state.turns.indexOf(turn))
    .filter(({ status }) => status === "success")
    .slice(-10)
    .flatMap(({ message, answer }) => [
      { role: "user", content: message },
      { role: "assistant", content: answer.slice(0, 8000) },
    ]);
}

// 有引用 ID 且能对应服务端的来源对象时才展示，避免把全部检索候选视为已引用。
function citedSources({ citations, diagnostics }) {
  if (!Array.isArray(citations) || !Array.isArray(diagnostics?.sources)) return [];
  const sourcesById = new Map();
  for (const source of diagnostics.sources) {
    if (typeof source?.id === "string" && typeof source.title === "string") {
      sourcesById.set(source.id, source);
    }
  }
  return [...new Set(citations)].filter((id) => sourcesById.has(id)).map((id) => sourcesById.get(id));
}

// 处理单轮请求。发送和重试共享状态迁移，避免重试再追加一组相同问答。
async function runTurn(turn) {
  if (state.request || !state.config) return;
  const request = new AbortController();
  state.request = request;
  turn.status = "loading";
  turn.answer = "正在处理…";
  turn.steps = [];
  turn.sources = [];
  turn.historyDropped = 0;
  setComposerState();
  renderConversation();
  selectTurn(turn);
  scrollToNewest();
  ui.status.textContent = "正在等待智能体回复。";

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: turn.message,
        history: historyFor(turn),
        strategy: turn.strategy || undefined,
      }),
      signal: request.signal,
    });
    const data = await response.json();
    // 新建会话后旧请求可能才返回，通过请求对象确认回包仍属于当前会话。
    if (state.request !== request) return;
    // 即使本轮返回错误，服务也可能带回出错前已经执行的工具步骤。
    turn.steps = Array.isArray(data.steps) ? data.steps : [];
    if (!response.ok || typeof data.answer !== "string") {
      turn.status = "error";
      turn.answer = typeof data.error === "string" ? data.error : "服务未能完成这一轮请求，请重试。";
    } else {
      turn.status = "success";
      turn.answer = data.answer;
      turn.sources = citedSources(data);
      const dropped = data.diagnostics?.history_dropped;
      if (Number.isInteger(dropped) && dropped > 0) turn.historyDropped = dropped;
    }
  } catch {
    if (state.request !== request) return;
    turn.status = "error";
    turn.answer = "请求中断，请检查连接后重试。";
  } finally {
    // 仅由当前请求解除发送锁，避免旧请求误改新请求的界面状态。
    if (state.request === request) {
      state.request = null;
      setComposerState();
      renderConversation();
      renderTrace();
      scrollToNewest();
      ui.status.textContent = turn.status === "success" ? "智能体已回复。" : turn.answer;
    }
  }
}

// 在提交时保存这一轮的策略。之后修改下拉框，不会改变当前轮的重试条件。
function submitTurn(message) {
  const prompt = message.trim();
  if (!prompt || !state.config || state.request) return;
  const turn = { message: prompt, strategy: ui.strategy.value };
  state.turns.push(turn);
  ui.textarea.value = "";
  resizeComposer();
  void runTurn(turn);
}

// 取消浏览器等待并丢弃旧会话，立即清空本页历史和所选轨迹。
function newConversation() {
  state.request?.abort();
  state.request = null;
  state.turns = [];
  state.selectedTurn = null;
  ui.textarea.value = "";
  ui.status.textContent = "已新建对话。";
  closeTrace(false);
  resizeComposer();
  renderConversation();
  renderTrace();
  ui.chatScroll.scrollTop = 0;
  ui.textarea.focus();
}

// 点击发送和回车都走表单提交，避免两套交互产生不同的校验结果。
ui.form.addEventListener("submit", (event) => {
  event.preventDefault();
  submitTurn(ui.textarea.value);
});
ui.textarea.addEventListener("input", resizeComposer);
ui.textarea.addEventListener("keydown", (event) => {
  // 输入法组合文字尚未确认或按 Shift + Enter 时，保留输入框原有行为。
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  ui.form.requestSubmit();
});
// 桌面和手机共用新建会话逻辑，当前会话按钮只定位到输入区。
for (const id of ["new-chat", "mobile-new-chat"]) {
  byId(id).addEventListener("click", newConversation);
}
byId("current-chat").addEventListener("click", () => {
  scrollToNewest();
  ui.textarea.focus();
});
ui.traceToggle.addEventListener("click", () => openTrace(ui.traceToggle));
ui.traceClose.addEventListener("click", () => closeTrace());
ui.traceBackdrop.addEventListener("click", () => closeTrace());
ui.traceBackdrop.tabIndex = -1;
// Esc 关闭抽屉，Tab 在首尾控件间循环，焦点不离开正在查看的面板。
document.addEventListener("keydown", (event) => {
  if (ui.tracePanel.dataset.open !== "true") return;
  if (event.key === "Escape") {
    closeTrace();
    return;
  }
  if (event.key !== "Tab") return;
  const controls = ui.tracePanel.querySelectorAll("button:not([disabled]), summary");
  const first = controls[0];
  const last = controls[controls.length - 1];
  if (event.shiftKey && document.activeElement === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  }
});
drawerLayout.addEventListener("change", () => closeTrace(drawerLayout.matches));
ui.retryConfig.addEventListener("click", loadConfig);

// 先初始化可以立即绘制的结构，再异步获取服务配置。
setDrawer(false);
renderTrace();
resizeComposer();
void loadConfig();
