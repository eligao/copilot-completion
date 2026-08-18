import { applyThinkingParams, ILLMAdapter } from './llmAdapter';
import { LLMRequest, LLMResponse, LLMError, normalizeBody } from './llmRequest';
import { readSSEStream, splitChunk, SSEChunk } from './sseStream';
import { ILogService } from '../log/logService';

/**
 * Builds the /completions request body. Common fields are set once; the
 * fimMode branch uses the native FIM minimal subset (+ suffix + extraBody
 * passthrough) and omits temperature / presence_penalty / frequency_penalty
 * (not accepted by Inception FIM) and thinking params; otherwise the
 * template-mode params and thinking params are added.
 * sendStream and send differ only in `stream` (an `undefined` `stream` key is
 * dropped by JSON.stringify, equivalent to the caller omitting it).
 */
function buildCompletionBody(request: LLMRequest, stream: boolean | undefined): Record<string, unknown> {
    const bodyObj: Record<string, unknown> = {
        model: request.model,
        prompt: request.prompt || '',
        max_tokens: request.max_tokens,
        top_p: request.top_p,
        n: request.n,
        stream,
        stop: request.stop,
    };
    if (request.fimMode) {
        if (request.suffix !== undefined) {
            bodyObj.suffix = request.suffix;
        }
        Object.assign(bodyObj, request.extraBody ?? {});
    } else {
        bodyObj.temperature = request.temperature;
        bodyObj.presence_penalty = request.presence_penalty;
        bodyObj.frequency_penalty = request.frequency_penalty;
        applyThinkingParams(bodyObj, request.capabilities, request.family);
    }
    return bodyObj;
}

export class OpenAICompletionAdapter implements ILLMAdapter {
    constructor(
        private readonly logService: ILogService,
    ) {}

    // SSE 解析循环内联（而非复用 readSSEStream）：sendStream() 是 async generator（需要
    // yield），而 readSSEStream() 是回调模式。在 async generator 内无法从回调中 yield。
    async *sendStream(request: LLMRequest, signal?: AbortSignal): AsyncGenerator<string, LLMResponse> {
        this.logService.debug(`[OpenAI] Streaming request | model=${request.model} | maxTokens=${request.max_tokens}`);

        const url = `${request.baseUrl}/completions`;

        // Common fields first; fimMode branch only adds the differences (see buildCompletionBody)
        const bodyObj = buildCompletionBody(request, true);

        const body = JSON.stringify(bodyObj);

        const response = await fetch(url, {
            method: 'POST', signal,
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${request.apiKey}`,
            },
            body: normalizeBody(body),
        });

        if (!response.ok) {
            const text = await response.text();
            this.logService.error(`[OpenAI] Request failed | status=${response.status} | error=${text}`);
            throw new LLMError(`OpenAI completions API failed: ${response.status}`, response.status, text + body);
        }

        const ct = response.headers.get('content-type') || '';
        // 非 SSE 回退：读取完整响应，yield 一次
        if (!ct.includes('text/event-stream')) {
            const jsonResponse = this._parseJSON(await response.text());
            yield jsonResponse.text;
            return jsonResponse;
        }

        // 真 SSE 流式：逐 token 输出
        // /completions 的 choices[0].text 是增量，与 send() 中 readSSEStream 处理一致
        let fullText = '';
        let finishReason = 'stop';
        const stream = response.body!.pipeThrough(new TextDecoderStream());
        const reader = stream.getReader();
        let extra = '';
        try {
            while (true) {
                if (signal?.aborted) {
                    return { text: fullText, finishReason };
                }
                const { value: rawChunk, done } = await reader.read();
                if (done) break;
                const chunkStr = rawChunk ?? '';
                const [lines, remainder] = splitChunk(extra + chunkStr);
                extra = remainder;
                for (const line of lines) {
                    if (line.startsWith(':')) continue;
                    const data = line.slice('data:'.length).trim();
                    if (data === '[DONE]') {
                        return { text: fullText, finishReason };
                    }
                    try {
                        const json = JSON.parse(data) as SSEChunk;
                        const choice = json.choices?.[0];
                        if (choice?.text !== undefined) {
                            const cumulative = choice.text as string;
                            if (cumulative) {
                                fullText += cumulative;
                                yield cumulative;
                            }
                        }
                        if (choice?.finish_reason) finishReason = choice.finish_reason;
                    } catch { /* skip malformed JSON */ }
                }
            }
        } finally {
            try { await reader.cancel(); } catch { /* ignore */ }
            try { await response.body?.cancel(); } catch { /* ignore */ }
        }
        return { text: fullText, finishReason };
    }

    async send(request: LLMRequest, signal?: AbortSignal): Promise<LLMResponse> {
        this.logService.debug(`[OpenAI] Sending request | model=${request.model} | maxTokens=${request.max_tokens} | temperature=${request.temperature}`);

        const url = `${request.baseUrl}/completions`;

        const bodyObj = buildCompletionBody(request, request.stream);

        const body = JSON.stringify(bodyObj);

        const response =  await fetch(url, {
            method: 'POST',
            signal,
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${request.apiKey}`,
            },
            body: normalizeBody(body),
        });

        if (!response.ok) {
            const text = await response.text();
            this.logService.error(`[OpenAI] Request failed | status=${response.status} | error=${text}`);
            throw new LLMError(`OpenAI completions API failed: ${response.status}`, response.status, text + body);
        }

        const ct = response.headers.get('content-type') || '';
        if (ct.includes('text/event-stream')) {
            let text = '';
            let finishReason = 'stop';
            await readSSEStream(response, signal, json => {
                const choice = json.choices?.[0];
                if (choice?.text) text += choice.text;
                if (choice?.finish_reason) finishReason = choice.finish_reason;
            });
            this.logService.debug(`[OpenAI] Streaming response complete | textLength=${text.length}`);
            return { text, finishReason };
        }
        const jsonResponse = this._parseJSON(await response.text());
        this.logService.debug(`[OpenAI] Response success | textLength=${jsonResponse.text.length} | finishReason=${jsonResponse.finishReason}`);
        return jsonResponse;
    }

    private _parseJSON(raw: string): LLMResponse {
        const json = JSON.parse(raw) as Record<string, unknown>;
        const choices = json.choices as Array<Record<string, unknown>>;
        return {
            text: choices[0]?.text as string || '',
            finishReason: choices[0]?.finish_reason as string || 'stop',
        };
    }
}
