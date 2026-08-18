import * as assert from 'assert';
import { OpenAICompletionAdapter } from '../../completions/shared/llm/openaiCompletionAdapter';
import { ILogService } from '../../completions/shared/log/logService';
import { LLMRequest } from '../../completions/shared/llm/llmRequest';

const noopLog: ILogService = {
    _serviceBrand: undefined,
    info: () => {},
    warn: () => {},
    error: () => {},
    debug: () => {},
    show: () => {},
};

const originalFetch = globalThis.fetch;

/** Stub globalThis.fetch, capture request bodies, return a JSON response. */
function stubFetch(responseBody: string, status = 200, contentType = 'application/json') {
    const calls: Array<{ url: string; body: string }> = [];
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
        calls.push({ url: String(input), body: init?.body ? String(init.body) : '' });
        return new Response(responseBody, {
            status,
            headers: { 'Content-Type': contentType },
        });
    }) as typeof fetch;
    return calls;
}

// 测试宿主是共享进程：stub 不得泄漏到其他 suite
teardown(() => {
    globalThis.fetch = originalFetch;
});

const baseRequest: LLMRequest = {
    model: 'mercury-edit-2',
    baseUrl: 'https://api.inceptionlabs.ai/v1/fim',
    apiKey: 'test-key',
    prompt: 'def foo():\n    return 1\n',
    max_tokens: 64,
    temperature: 0,
    top_p: 1,
    n: 1,
    stream: false,
    stop: ['\n\n\n'],
};

suite('OpenAICompletionAdapter', () => {

    suite('send()', () => {

        test('fimMode: body is the minimal subset with suffix + extraBody, no chat params', async () => {
            const calls = stubFetch(JSON.stringify({
                choices: [{ text: '    return 2\n', finish_reason: 'stop' }],
            }));
            const adapter = new OpenAICompletionAdapter(noopLog);

            const response = await adapter.send({
                ...baseRequest,
                suffix: '\nprint(foo())',
                fimMode: true,
                extraBody: { presence_penalty: 0 },
            });

            assert.strictEqual(response.text, '    return 2\n');
            assert.strictEqual(calls.length, 1);
            assert.strictEqual(calls[0].url, 'https://api.inceptionlabs.ai/v1/fim/completions');

            const body = JSON.parse(calls[0].body) as Record<string, unknown>;
            assert.strictEqual(body.model, 'mercury-edit-2');
            assert.strictEqual(body.prompt, 'def foo():\n    return 1\n');
            assert.strictEqual(body.suffix, '\nprint(foo())');
            assert.strictEqual(body.max_tokens, 64);
            assert.strictEqual(body.stream, false);
            assert.strictEqual(body.presence_penalty, 0); // via extraBody
            assert.strictEqual(body.top_p, 1);
            assert.strictEqual(body.n, 1);
            assert.deepStrictEqual(body.stop, ['\n\n\n']);
            assert.ok(!('temperature' in body), 'fimMode body must not contain temperature');
            assert.ok(!('frequency_penalty' in body), 'fimMode body must not contain frequency_penalty');
        });

        test('fimMode without suffix: no suffix key in body', async () => {
            const calls = stubFetch(JSON.stringify({
                choices: [{ text: 'x', finish_reason: 'stop' }],
            }));
            const adapter = new OpenAICompletionAdapter(noopLog);

            await adapter.send({ ...baseRequest, fimMode: true });

            const body = JSON.parse(calls[0].body) as Record<string, unknown>;
            assert.ok(!('suffix' in body), 'body must not contain suffix when request.suffix is undefined');
        });

        test('fimMode unset: body matches the original template behavior (regression anchor)', async () => {
            const calls = stubFetch(JSON.stringify({
                choices: [{ text: 'x', finish_reason: 'stop' }],
            }));
            const adapter = new OpenAICompletionAdapter(noopLog);

            await adapter.send({
                ...baseRequest,
                presence_penalty: 1,
                frequency_penalty: 0.2,
                stream: true,
                capabilities: { thinking: true, reasoning_effort: 'medium' },
            });

            const body = JSON.parse(calls[0].body) as Record<string, unknown>;
            assert.strictEqual(body.model, 'mercury-edit-2');
            assert.strictEqual(body.prompt, 'def foo():\n    return 1\n');
            assert.strictEqual(body.max_tokens, 64);
            assert.strictEqual(body.temperature, 0);
            assert.strictEqual(body.top_p, 1);
            assert.strictEqual(body.n, 1);
            assert.strictEqual(body.stream, true);
            assert.strictEqual(body.presence_penalty, 1);
            assert.strictEqual(body.frequency_penalty, 0.2);
            assert.deepStrictEqual(body.stop, ['\n\n\n']);
            assert.ok(!('suffix' in body), 'non-fimMode body must not contain suffix');
        });
    });

    suite('sendStream()', () => {

        test('fimMode: stream forced true, minimal subset, non-SSE response yielded once', async () => {
            const calls = stubFetch(JSON.stringify({
                choices: [{ text: '    return 2\n', finish_reason: 'stop' }],
            }));
            const adapter = new OpenAICompletionAdapter(noopLog);

            const chunks: string[] = [];
            const gen = adapter.sendStream({
                ...baseRequest,
                suffix: '\nprint(foo())',
                fimMode: true,
            });
            let step = await gen.next();
            while (!step.done) {
                chunks.push(step.value);
                step = await gen.next();
            }
            const finish = step.value; // generator return value = LLMResponse

            const body = JSON.parse(calls[0].body) as Record<string, unknown>;
            assert.strictEqual(body.stream, true); // sendStream always forces streaming
            assert.strictEqual(body.suffix, '\nprint(foo())');
            assert.ok(!('temperature' in body), 'fimMode body must not contain temperature');
            assert.ok(!('presence_penalty' in body), 'fimMode body must not contain presence_penalty');
            assert.ok(!('frequency_penalty' in body), 'fimMode body must not contain frequency_penalty');
            assert.deepStrictEqual(chunks, ['    return 2\n']);
            assert.strictEqual(finish.text, '    return 2\n');
        });
    });
});
