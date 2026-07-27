#!/usr/bin/env bun

import { afterEach, describe, expect, mock, spyOn, test } from "bun:test";
import { mkdtemp, readFile, rm, writeFile } from "fs/promises";
import { tmpdir } from "os";
import { join } from "path";
import type { SDKMessage } from "@anthropic-ai/claude-agent-sdk";

describe("runClaudeWithSdk", () => {
  const originalRunnerTemp = process.env.RUNNER_TEMP;
  let tempDir: string | undefined;

  afterEach(async () => {
    if (tempDir) {
      await rm(tempDir, { recursive: true, force: true });
      tempDir = undefined;
    }
    process.env.RUNNER_TEMP = originalRunnerTemp;
  });

  test("summarizes progress without exposing message or tool contents", async () => {
    const { summarizeSdkProgress } = await import("../src/run-claude-sdk");
    const message = {
      type: "assistant",
      message: {
        content: [
          { type: "text", text: "private response" },
          {
            type: "tool_use",
            id: "tool-1",
            name: "Read",
            input: { file_path: "/secret/path" },
          },
        ],
        stop_reason: "tool_use",
        usage: { input_tokens: 100, output_tokens: 20 },
      },
    } as unknown as SDKMessage;

    const summary = summarizeSdkProgress(message);

    expect(summary).toBe(
      "model response received; stop=tool_use; input_tokens=100; output_tokens=20; tools=Read",
    );
    expect(summary).not.toContain("private response");
    expect(summary).not.toContain("/secret/path");
  });

  test("reports API retries without exposing request data", async () => {
    const { summarizeSdkProgress } = await import("../src/run-claude-sdk");
    const message = {
      type: "system",
      subtype: "api_retry",
      attempt: 2,
      max_retries: 3,
      retry_delay_ms: 4000,
      error_status: 429,
      error: "rate_limit",
    } as unknown as SDKMessage;

    expect(summarizeSdkProgress(message)).toBe(
      "API retry 2/3 after HTTP 429; waiting 4000ms",
    );
  });

  test("writes the execution file when the SDK throws after yielding messages", async () => {
    const consoleErrorSpy = spyOn(console, "error").mockImplementation(
      () => {},
    );
    const consoleLogSpy = spyOn(console, "log").mockImplementation(() => {});

    tempDir = await mkdtemp(join(tmpdir(), "claude-sdk-"));
    process.env.RUNNER_TEMP = tempDir;

    const promptPath = join(tempDir, "prompt.txt");
    await writeFile(promptPath, "test prompt");

    const initMessage = {
      type: "system",
      subtype: "init",
      session_id: "session-123",
      model: "claude-sonnet-4-6",
    };

    mock.module("@anthropic-ai/claude-agent-sdk", () => ({
      query: async function* () {
        yield initMessage;
        throw new Error("Claude Code returned error_max_turns");
      },
    }));

    try {
      const { runClaudeWithSdk } = await import("../src/run-claude-sdk");

      await expect(
        runClaudeWithSdk(promptPath, {
          sdkOptions: {},
          showFullOutput: false,
          hasJsonSchema: false,
        }),
      ).rejects.toThrow("SDK execution error");

      const executionFile = join(tempDir, "claude-execution-output.json");
      await expect(readFile(executionFile, "utf-8")).resolves.toBe(
        JSON.stringify([initMessage], null, 2),
      );
    } finally {
      consoleErrorSpy.mockRestore();
      consoleLogSpy.mockRestore();
    }
  });
});
