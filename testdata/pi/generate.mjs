// Run beside an installation of @earendil-works/pi-agent-core@1.8.0.
// stdout contains only the normalized reference traces used by parity_test.go.
import { Agent } from "@earendil-works/pi-agent-core";
import { createAssistantMessageEventStream } from "@earendil-works/pi-ai";

const model = { id: "fixture", api: "fixture", provider: "fixture" };
const usage = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } };
function label(m) {
  return m.role === "toolResult" ? m.role + "/" + m.toolCallId : m.role;
}

async function trace(scenario) {
  const events = [], requests = [];
  let release;
  const secondFinished = new Promise(resolve => { release = resolve; });
  const tools = [{
    name: "lookup", label: "Lookup", description: "Lookup", parameters: { type: "object" },
    executionMode: scenario === "sequential" ? "sequential" : "parallel",
    async execute(id) {
      if (scenario === "parallel" && id === "A") await secondFinished;
      return { content: [{ type: "text", text: id }], details: {}, terminate: scenario === "terminate" };
    }
  }];
  const scripted = () => {
    const result = createAssistantMessageEventStream();
    const first = requests.length === 1;
    const useTools = first && scenario !== "steering";
    const calls = (["parallel", "sequential"].includes(scenario) ? ["A","B"] : ["A"])
      .map(id => ({ type:"toolCall", id, name:"lookup", arguments:{} }));
    const reason = useTools ? (scenario === "length" ? "length" : "toolUse") : "stop";
    const message = { ...model, model:model.id, role:"assistant", content:useTools ? calls : [{type:"text",text:"ok"}],
      stopReason:reason, usage, timestamp:0 };
    queueMicrotask(() => result.push({ type:"done", reason, message }));
    return result;
  };
  const agent = new Agent({
    initialState:{ model, tools },
    streamFn:(_model,context) => {
      requests.push(context.messages.map(label).join(","));
      return scripted();
    }
  });
  agent.subscribe(e => {
    const parts = [e.type];
    if (e.message) parts.push(label(e.message));
    if (e.toolCallId) parts.push(e.toolCallId);
    if (e.type === "tool_execution_end") parts.push(e.isError ? "error" : "ok");
    events.push(parts.join(" "));
    if (e.type === "tool_execution_end" && e.toolCallId === "B") release();
    if (e.type === "turn_end" && scenario === "steering" && requests.length === 1) {
      const user = text => ({role:"user",content:text,timestamp:0});
      agent.steer(user("interrupt"));
      agent.followUp(user("later"));
    }
  });
  await agent.prompt("go");
  return { events, requests, history:agent.state.messages.map(label) };
}
const fixtures = {};
for (const scenario of ["parallel","sequential","terminate","length","steering"]) {
  fixtures[scenario] = await trace(scenario);
}
console.log(JSON.stringify(fixtures,null,2));
