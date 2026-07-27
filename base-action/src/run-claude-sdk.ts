import * as core from "@actions/core";
import { readFile, access } from "fs/promises";
import { dirname, join } from "path";
import { query } from "@anthropic-ai/claude-agent-sdk";
import type {
  SDKMessage,
  SDKResultMessage,
  SDKUserMessage,
} from "@anthropic-ai/claude-agent-sdk";
import type { ParsedSdkOptions } from "./parse-sdk-options";
import { writeExecutionFile } from "./execution-file";

export type ClaudeRunResult = {
  executionFile?: string;
  sessionId?: string;
  conclusion: "success" | "failure";
  structuredOutput?: string;
};

/** Filename for the user request file, written by prompt generation */
const USER_REQUEST_FILENAME = "claude-user-request.txt";

/**
 * Check if a file exists
 */
async function fileExists(path: string): Promise<boolean> {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}

/**
 * Creates a prompt configuration for the SDK.
 * If a user request file exists alongside the prompt file, returns a multi-block
 * SDKUserMessage that enables slash command processing in the CLI.
 * Otherwise, returns the prompt as a simple string.
 */
async function createPromptConfig(
  promptPath: string,
  showFullOutput: boolean,
): Promise<string | AsyncIterable<SDKUserMessage>> {
  const promptContent = await readFile(promptPath, "utf-8");

  // Check for user request file in the same directory
  const userRequestPath = join(dirname(promptPath), USER_REQUEST_FILENAME);
  const hasUserRequest = await fileExists(userRequestPath);

  if (!hasUserRequest) {
    // No user request file - use simple string prompt
    return promptContent;
  }

  // User request file exists - create multi-block message
  const userRequest = await readFile(userRequestPath, "utf-8");
  if (showFullOutput) {
    console.log("Using multi-block message with user request:", userRequest);
  } else {
    console.log("Using multi-block message with user request (content hidden)");
  }

  // Create an async generator that yields a single multi-block message
  // The context/instructions go first, then the user's actual request last
  // This allows the CLI to detect and process slash commands in the user request
  async function* createMultiBlockMessage(): AsyncGenerator<SDKUserMessage> {
    yield {
      type: "user",
      session_id: "",
      message: {
        role: "user",
        content: [
          { type: "text", text: promptContent }, // Instructions + GitHub context
          { type: "text", text: userRequest }, // User's request (may be a slash command)
        ],
      },
      parent_tool_use_id: null,
    };
  }

  return createMultiBlockMessage();
}

/**
 * Sanitizes SDK output to match CLI sanitization behavior
 */
export function summarizeSdkProgress(message: SDKMessage): string | null {
  if (message.type === "system" && message.subtype === "status") {
    if (message.status === "requesting") {
      return "API request started";
    }
    if (message.status === "compacting") {
      return "compacting conversation context";
    }
    return "API request finished";
  }

  if (message.type === "system" && message.subtype === "api_retry") {
    const status = message.error_status
      ? `HTTP ${message.error_status}`
      : message.error;
    return `API retry ${message.attempt}/${message.max_retries} after ${status}; waiting ${message.retry_delay_ms}ms`;
  }

  if (message.type === "assistant") {
    const tools = message.message.content
      .filter((block) => block.type === "tool_use")
      .map((block) => block.name);
    const usage = message.message.usage;
    const stopSummary = message.message.stop_reason
      ? `; stop=${message.message.stop_reason}`
      : "";
    const toolSummary = tools.length > 0 ? `; tools=${tools.join(",")}` : "";
    return `model response received${stopSummary}; input_tokens=${usage.input_tokens}; output_tokens=${usage.output_tokens}${toolSummary}`;
  }

  if (message.type === "user" && Array.isArray(message.message.content)) {
    const results = message.message.content.filter(
      (block) => block.type === "tool_result",
    );
    if (results.length > 0) {
      const errors = results.filter((block) => block.is_error).length;
      return `tool execution completed; results=${results.length}; errors=${errors}`;
    }
  }

  if (message.type === "tool_progress") {
    return `tool running; name=${message.tool_name}; elapsed=${message.elapsed_time_seconds}s`;
  }

  return null;
}

/** Sanitizes SDK output without exposing prompts, responses, or tool arguments. */
function sanitizeSdkOutput(
  message: SDKMessage,
  showFullOutput: boolean,
  showProgress: boolean,
): string | null {
  if (showFullOutput) {
    return JSON.stringify(message, null, 2);
  }

  // System initialization - safe to show
  if (message.type === "system" && message.subtype === "init") {
    return JSON.stringify(
      {
        type: "system",
        subtype: "init",
        message: "Claude Code initialized",
        model: "model" in message ? message.model : "unknown",
      },
      null,
      2,
    );
  }

  // Result messages - show sanitized summary
  if (message.type === "result") {
    const resultMsg = message as SDKResultMessage;
    return JSON.stringify(
      {
        type: "result",
        subtype: resultMsg.subtype,
        is_error: resultMsg.is_error,
        duration_ms: resultMsg.duration_ms,
        num_turns: resultMsg.num_turns,
        total_cost_usd: resultMsg.total_cost_usd,
        permission_denials_count: resultMsg.permission_denials?.length ?? 0,
      },
      null,
      2,
    );
  }

  return showProgress ? summarizeSdkProgress(message) : null;
}

/**
 * Run Claude using the Agent SDK
 */
export async function runClaudeWithSdk(
  promptPath: string,
  { sdkOptions, showFullOutput, hasJsonSchema }: ParsedSdkOptions,
): Promise<ClaudeRunResult> {
  // Create prompt configuration - may be a string or multi-block message
  const prompt = await createPromptConfig(promptPath, showFullOutput);

  if (!showFullOutput) {
    console.log(
      "Running Claude Code via SDK (full output hidden for security)...",
    );
    console.log(
      "Rerun in debug mode or enable `show_full_output: true` in your workflow file for full output.",
    );
  }

  console.log(`Running Claude with prompt from file: ${promptPath}`);
  // Log SDK options without env (which could contain sensitive data)
  const { env, extraArgs, ...optionsToLog } = sdkOptions;
  console.log("SDK options:", JSON.stringify(optionsToLog, null, 2));

  const messages: SDKMessage[] = [];
  let resultMessage: SDKResultMessage | undefined;
  const showProgress =
    !showFullOutput && process.env.CLAUDE_CODE_ACTION_PROGRESS === "1";
  const startedAt = Date.now();
  let lastEventAt = startedAt;
  let lastEvent = "Claude Code initialized";
  const progressInterval = showProgress
    ? setInterval(() => {
        const idleSeconds = Math.round((Date.now() - lastEventAt) / 1000);
        const elapsedSeconds = Math.round((Date.now() - startedAt) / 1000);
        console.log(
          `[claude-progress +${elapsedSeconds}s] no SDK event for ${idleSeconds}s; last=${lastEvent}`,
        );
      }, 60_000)
    : undefined;

  try {
    for await (const message of query({ prompt, options: sdkOptions })) {
      messages.push(message);

      const sanitized = sanitizeSdkOutput(
        message,
        showFullOutput,
        showProgress,
      );
      if (sanitized) {
        const elapsedSeconds = Math.round((Date.now() - startedAt) / 1000);
        console.log(
          showProgress && message.type !== "result"
            ? `[claude-progress +${elapsedSeconds}s] ${sanitized}`
            : sanitized,
        );
        lastEventAt = Date.now();
        lastEvent = sanitized;
      }

      if (message.type === "result") {
        resultMessage = message as SDKResultMessage;
      }
    }
  } catch (error) {
    console.error("SDK execution error:", error);
    await writeExecutionFile(messages);
    throw new Error(`SDK execution error: ${error}`);
  } finally {
    if (progressInterval) {
      clearInterval(progressInterval);
    }
  }

  const result: ClaudeRunResult = {
    conclusion: "failure",
  };

  const executionFile = await writeExecutionFile(messages);
  if (executionFile) {
    result.executionFile = executionFile;
  }

  // Extract session_id from system.init message
  const initMessage = messages.find(
    (m) => m.type === "system" && "subtype" in m && m.subtype === "init",
  );
  if (initMessage && "session_id" in initMessage && initMessage.session_id) {
    result.sessionId = initMessage.session_id as string;
    core.info(`Set session_id: ${result.sessionId}`);
  }

  if (!resultMessage) {
    core.error("No result message received from Claude");
    throw new Error("No result message received from Claude");
  }

  const isSuccess = resultMessage.subtype === "success";
  result.conclusion = isSuccess ? "success" : "failure";

  // Handle structured output
  if (hasJsonSchema) {
    if (
      isSuccess &&
      "structured_output" in resultMessage &&
      resultMessage.structured_output
    ) {
      result.structuredOutput = JSON.stringify(resultMessage.structured_output);
      core.info(
        `Set structured_output with ${Object.keys(resultMessage.structured_output as object).length} field(s)`,
      );
    } else {
      core.setFailed(
        `--json-schema was provided but Claude did not return structured_output. Result subtype: ${resultMessage.subtype}`,
      );
      result.conclusion = "failure";
      throw new Error(
        `--json-schema was provided but Claude did not return structured_output. Result subtype: ${resultMessage.subtype}`,
      );
    }
  }

  if (!isSuccess) {
    if ("errors" in resultMessage && resultMessage.errors) {
      core.error(`Execution failed: ${resultMessage.errors.join(", ")}`);
    }
    throw new Error(
      `Claude execution failed: ${
        "errors" in resultMessage && resultMessage.errors
          ? resultMessage.errors.join(", ")
          : "unknown error"
      }`,
    );
  }

  return result;
}
