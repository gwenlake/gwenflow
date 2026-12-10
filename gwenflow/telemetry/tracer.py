import contextvars
import functools
import inspect
import json
import time
from contextlib import contextmanager
from typing import Any, Callable

from gwenflow.logger import logger
from gwenflow.telemetry import _semconv as sc
from gwenflow.telemetry._settings import (
    is_tracing_enabled,
    should_propagate_baggage,
    should_report_llm_usage,
)
from gwenflow.telemetry.utils import (
    capture_agent_finish_reason,
    capture_agent_usage,
    capture_finish_reason,
    capture_llm_usage,
    capture_tool_calls,
    error_type,
    record_documents,
    record_inputs,
    record_outputs,
)

_telemetry_context: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "gwenflow_telemetry_context", default=None
)

_UNSET = object()

_BAGGAGE_VALUE_MAX_CHARS = 1024


def attribute_value(value: Any) -> Any:
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)) and all(isinstance(v, (str, bool, int, float)) for v in value):
        return list(value)
    return json.dumps(value, default=str)


def _baggage_value(value: Any) -> str | None:
    if isinstance(value, str):
        encoded = value
    elif isinstance(value, (bool, int, float)):
        encoded = str(value)
    else:
        encoded = json.dumps(value, default=str)
    if not encoded or len(encoded) > _BAGGAGE_VALUE_MAX_CHARS:
        return None
    return encoded


def _attach_baggage(metadata: dict[str, Any] | None) -> Callable[[], None]:
    if not metadata or not should_propagate_baggage():
        return lambda: None
    try:
        from opentelemetry import baggage
        from opentelemetry import context as otel_context
    except ImportError:
        return lambda: None

    ctx = otel_context.get_current()
    for key, value in metadata.items():
        encoded = _baggage_value(value)
        if encoded is None:
            logger.debug(f"Telemetry context '{key}' is not carried as baggage (empty or over the size limit).")
            continue
        ctx = baggage.set_baggage(key, encoded, context=ctx)
    token = otel_context.attach(ctx)

    def restore() -> None:
        if otel_context.get_current() is ctx:
            otel_context.detach(token)

    return restore


def _suppress_key() -> object:
    try:
        from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY

        return _SUPPRESS_INSTRUMENTATION_KEY
    except ImportError:
        return "suppress_instrumentation"


def _suppressed() -> bool:
    try:
        from opentelemetry import context as otel_context
    except ImportError:
        return False
    return bool(otel_context.get_value(_suppress_key()))


def _update_stream_state(chunk: Any, content: str, tool_calls: Any) -> tuple[str, Any]:
    if getattr(chunk, "event_type", "content") != "content" or _is_run_result(chunk):
        return content, tool_calls
    if getattr(chunk, "content", None):
        content += chunk.content
    if getattr(chunk, "tool_calls", None):
        tool_calls = chunk.tool_calls
    return content, tool_calls


def _carries_usage(chunk: Any) -> bool:
    usage = getattr(chunk, "usage", None)
    counts = (getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None))
    return any(isinstance(count, int) and count > 0 for count in counts)


def _carries_output(chunk: Any) -> bool:
    return any(getattr(chunk, key, None) for key in ("content", "thinking", "tool_calls"))


def _is_run_result(chunk: Any) -> bool:
    return hasattr(chunk, "finish_reason") and hasattr(chunk, "events")


def _stream_completed(last: Any) -> bool:
    return getattr(last, "event_type", None) == "completed"


def _final_content(last: Any, content: str) -> str:
    if _is_run_result(last) and last.content is not None:
        return last.content
    return content


class _NoopSpan:
    def set_attribute(self, key: str, value: Any) -> None:
        pass


class DecoratorTracer:
    def __init__(self, tracer_name: str = "gwenflow"):
        self.tracer_name = tracer_name
        self._tracer = None

    def _get_tracer(self):
        if self._tracer is None:
            from opentelemetry import trace

            self._tracer = trace.get_tracer(self.tracer_name)
        return self._tracer

    @contextmanager
    def context(self, metadata: dict[str, Any] | None = None):
        prev = _telemetry_context.get()
        merged: dict[str, Any] = dict(prev) if prev else {}
        if metadata:
            merged.update(metadata)
        _telemetry_context.set(merged)
        restore_baggage = _attach_baggage(metadata)
        try:
            yield
        finally:
            _telemetry_context.set(prev)
            restore_baggage()

    @contextmanager
    def span(self, name: str, kind: str = sc.SPAN_KIND_CHAIN):
        """A plain span around a block of code, a no-op when tracing is off.

        Yields an object with `set_attribute(key, value)`; errors raised in
        the block are recorded on the span and re-raised.
        """
        if not is_tracing_enabled() or _suppressed():
            yield _NoopSpan()
            return
        from opentelemetry import context as otel_context
        from opentelemetry import trace

        span = self._get_tracer().start_span(name)
        token = otel_context.attach(trace.set_span_in_context(span))
        try:
            span.set_attribute(sc.OPENINFERENCE_SPAN_KIND, kind)
            self._apply_context(span)
            yield span
            self._ok(span)
        except Exception as e:
            self._error(span, e)
            raise
        finally:
            otel_context.detach(token)
            span.end()

    @contextmanager
    def suppress(self):
        try:
            from opentelemetry import context as otel_context
        except ImportError:
            yield
            return
        ctx = otel_context.set_value(_suppress_key(), True)
        token = otel_context.attach(ctx)
        try:
            yield
        finally:
            if otel_context.get_current() is ctx:
                otel_context.detach(token)

    def session(
        self,
        session_id: str | None = None,
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        attrs: dict[str, Any] = dict(metadata or {})
        if session_id is not None:
            attrs[sc.SESSION_ID] = str(session_id)
        if user_id is not None:
            attrs[sc.USER_ID] = str(user_id)
        return self.context(metadata=attrs or None)

    def _apply_context(self, span) -> None:
        attrs = _telemetry_context.get()
        if not attrs:
            return
        for key, value in attrs.items():
            span.set_attribute(key, attribute_value(value))

    def _record_start(self, span, kind_name: str, instance: Any, func: Any, args: tuple, kwargs: dict) -> None:
        try:
            self._apply_context(span)
            record_inputs(span, kind_name, instance, func, args, kwargs)
        except Exception as e:
            logger.debug(f"Telemetry failed to record span inputs: {e}")

    def _record_time_to_first_token(self, span, started: float) -> None:
        span.set_attribute(sc.LLM_TIME_TO_FIRST_TOKEN_MS, (time.perf_counter() - started) * 1000)

    def _record_finish(
        self,
        span,
        kind_name: str,
        result: Any,
        content: Any = _UNSET,
        tool_calls: Any = _UNSET,
        usage_source: Any = _UNSET,
    ) -> None:
        """Record outputs without ever masking a call that already succeeded.

        Streaming callers pass the accumulated `content`/`tool_calls`; the others
        let this read them off the result.
        """
        try:
            if content is _UNSET:
                content = getattr(result, "content", "") or ""
            if tool_calls is _UNSET:
                tool_calls = getattr(result, "tool_calls", None)
            if usage_source is _UNSET:
                usage_source = result
            self._finalize(span, kind_name, result, content, tool_calls, usage_source)
        except Exception as e:
            logger.debug(f"Telemetry failed to record span outputs: {e}")

    def _finalize(self, span, kind_name: str, result: Any, content: str, tool_calls: Any, usage_source: Any) -> None:
        if kind_name == "LLM":
            if should_report_llm_usage():
                capture_llm_usage(span, usage_source)
            capture_finish_reason(span, result)
        elif kind_name == "AGENT":
            capture_agent_usage(span, result)
            capture_agent_finish_reason(span, result)
        elif kind_name == "RETRIEVER":
            record_documents(span, sc.RETRIEVAL_DOCUMENTS, result)
            return
        elif kind_name == "RERANKER":
            record_documents(span, sc.RERANKING_OUTPUT_DOCUMENTS, result)
            return
        elif kind_name == "EMBEDDING":
            return
        tc_json = capture_tool_calls(span, tool_calls)
        record_outputs(span, content, tc_json, result)

    def _ok(self, span) -> None:
        from opentelemetry.trace import StatusCode

        status = getattr(span, "status", None)
        if status is not None and status.status_code is StatusCode.ERROR:
            return
        span.set_status(StatusCode.OK)

    def _error(self, span, exc: BaseException) -> None:
        from opentelemetry.trace import StatusCode

        span.set_status(StatusCode.ERROR, str(exc))
        span.record_exception(exc)
        span.set_attribute(sc.ERROR_TYPE, error_type(exc))

    def _interrupted(self, span, exc: BaseException) -> None:
        """Record a call cut short rather than failed.

        A stream its consumer dropped, a cancelled task: the status stays unset,
        and the attribute says what happened.
        """
        span.set_attribute(sc.INTERRUPTED, type(exc).__name__)

    def _end_stream_early(self, span, exc: BaseException, last: Any) -> None:
        if _stream_completed(last):
            self._ok(span)
        else:
            self._interrupted(span, exc)

    def mark_error(
        self,
        exc: BaseException | None = None,
        *,
        message: str | None = None,
        error_type: str | None = None,
    ) -> None:
        """Report, on the current gwenflow span, a failure the call handles itself.

        A tool error is handed back to the model as the tool's result: the call
        returns normally, and its span would read as a success. `_ok` keeps an
        error set from inside, so the span ends as failed. Pass the exception
        when there is one, else a `message`; `error_type` overrides the class.
        """
        if not is_tracing_enabled() or _suppressed():
            return
        try:
            from opentelemetry import trace
            from opentelemetry.trace import StatusCode
        except ImportError:
            return
        span = trace.get_current_span()
        if not span.is_recording():
            return
        try:
            if exc is not None:
                self._error(span, exc)
            else:
                span.set_status(StatusCode.ERROR, message)
            if error_type:
                span.set_attribute(sc.ERROR_TYPE, error_type)
        except Exception as e:
            logger.debug(f"Telemetry failed to record a handled error: {e}")

    def record_agent_result(self, result: Any) -> None:
        if not is_tracing_enabled() or _suppressed():
            return
        try:
            from opentelemetry import trace
        except ImportError:
            return
        span = trace.get_current_span()
        if not span.is_recording():
            return
        try:
            capture_agent_usage(span, result)
            capture_agent_finish_reason(span, result)
            content = getattr(result, "content", None)
            if content:
                record_outputs(span, content, None, None)
        except Exception as e:
            logger.debug(f"Telemetry failed to record the agent result: {e}")

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        if not is_tracing_enabled() or _suppressed():
            return
        try:
            from opentelemetry import trace
        except ImportError:
            return
        span = trace.get_current_span()
        if not span.is_recording():
            return
        try:
            for key, value in attributes.items():
                if value is not None:
                    span.set_attribute(key, attribute_value(value))
        except Exception as e:
            logger.debug(f"Telemetry failed to set span attributes: {e}")

    def _wrap_logic(self, name_attr: str, kind_name: str, name_override: str | None = None):
        def decorator(func):
            def make_name(instance: Any) -> str:
                return name_override or f"{kind_name}:{getattr(instance, name_attr, 'unknown')}"

            # 1. ASYNC GENERATOR
            if inspect.isasyncgenfunction(func):

                @functools.wraps(func)
                async def wrapper(instance, *args, **kwargs):
                    if not is_tracing_enabled() or _suppressed():
                        async for chunk in func(instance, *args, **kwargs):
                            yield chunk
                        return

                    from opentelemetry import context as otel_context
                    from opentelemetry import trace

                    span = self._get_tracer().start_span(make_name(instance))
                    started = time.perf_counter()
                    ctx = trace.set_span_in_context(span)
                    token = otel_context.attach(ctx)
                    try:
                        self._record_start(span, kind_name, instance, func, args, kwargs)
                    finally:
                        otel_context.detach(token)

                    agen = func(instance, *args, **kwargs)
                    content, tool_calls, last, usage_chunk = "", None, None, None
                    awaiting_first_token = kind_name == "LLM"
                    try:
                        while True:
                            token = otel_context.attach(ctx)
                            try:
                                chunk = await agen.__anext__()
                            except StopAsyncIteration:
                                break
                            finally:
                                otel_context.detach(token)
                            last = chunk
                            if _carries_usage(chunk):
                                usage_chunk = chunk
                            if awaiting_first_token and _carries_output(chunk):
                                awaiting_first_token = False
                                self._record_time_to_first_token(span, started)
                            content, tool_calls = _update_stream_state(chunk, content, tool_calls)
                            yield chunk
                        self._record_finish(
                            span, kind_name, last, _final_content(last, content), tool_calls, usage_chunk
                        )
                        self._ok(span)
                    except Exception as e:
                        self._error(span, e)
                        raise
                    except BaseException as e:
                        token = otel_context.attach(ctx)
                        try:
                            await agen.aclose()
                        finally:
                            otel_context.detach(token)
                        self._end_stream_early(span, e, last)
                        raise
                    finally:
                        span.end()

                return wrapper

            # 2. ASYNC FUNCTION
            if inspect.iscoroutinefunction(func):

                @functools.wraps(func)
                async def wrapper(instance, *args, **kwargs):
                    if not is_tracing_enabled() or _suppressed():
                        return await func(instance, *args, **kwargs)

                    from opentelemetry import context as otel_context
                    from opentelemetry import trace

                    span = self._get_tracer().start_span(make_name(instance))
                    token = otel_context.attach(trace.set_span_in_context(span))
                    try:
                        self._record_start(span, kind_name, instance, func, args, kwargs)
                        result = await func(instance, *args, **kwargs)
                        self._record_finish(span, kind_name, result)
                        self._ok(span)
                        return result
                    except Exception as e:
                        self._error(span, e)
                        raise
                    except BaseException as e:
                        self._interrupted(span, e)
                        raise
                    finally:
                        otel_context.detach(token)
                        span.end()

                return wrapper

            # 3. SYNC GENERATOR
            if inspect.isgeneratorfunction(func):

                @functools.wraps(func)
                def wrapper(instance, *args, **kwargs):
                    if not is_tracing_enabled() or _suppressed():
                        yield from func(instance, *args, **kwargs)
                        return

                    from opentelemetry import context as otel_context
                    from opentelemetry import trace

                    span = self._get_tracer().start_span(make_name(instance))
                    started = time.perf_counter()
                    ctx = trace.set_span_in_context(span)
                    token = otel_context.attach(ctx)
                    try:
                        self._record_start(span, kind_name, instance, func, args, kwargs)
                    finally:
                        otel_context.detach(token)

                    gen = func(instance, *args, **kwargs)
                    content, tool_calls, last, usage_chunk = "", None, None, None
                    awaiting_first_token = kind_name == "LLM"
                    try:
                        while True:
                            token = otel_context.attach(ctx)
                            try:
                                chunk = next(gen)
                            except StopIteration:
                                break
                            finally:
                                otel_context.detach(token)
                            last = chunk
                            if _carries_usage(chunk):
                                usage_chunk = chunk
                            if awaiting_first_token and _carries_output(chunk):
                                awaiting_first_token = False
                                self._record_time_to_first_token(span, started)
                            content, tool_calls = _update_stream_state(chunk, content, tool_calls)
                            yield chunk
                        self._record_finish(
                            span, kind_name, last, _final_content(last, content), tool_calls, usage_chunk
                        )
                        self._ok(span)
                    except Exception as e:
                        self._error(span, e)
                        raise
                    except BaseException as e:
                        token = otel_context.attach(ctx)
                        try:
                            gen.close()
                        finally:
                            otel_context.detach(token)
                        self._end_stream_early(span, e, last)
                        raise
                    finally:
                        span.end()

                return wrapper

            # 4. SYNC FUNCTION
            @functools.wraps(func)
            def wrapper(instance, *args, **kwargs):
                if not is_tracing_enabled() or _suppressed():
                    return func(instance, *args, **kwargs)

                from opentelemetry import context as otel_context
                from opentelemetry import trace

                span = self._get_tracer().start_span(make_name(instance))
                token = otel_context.attach(trace.set_span_in_context(span))
                try:
                    self._record_start(span, kind_name, instance, func, args, kwargs)
                    result = func(instance, *args, **kwargs)
                    self._record_finish(span, kind_name, result)
                    self._ok(span)
                    return result
                except Exception as e:
                    self._error(span, e)
                    raise
                except BaseException as e:
                    self._interrupted(span, e)
                    raise
                finally:
                    otel_context.detach(token)
                    span.end()

            return wrapper

        return decorator

    def llm(self, name: str | None = None):
        return self._wrap_logic("model", "LLM", name)

    def agent(self, name: str | None = None):
        return self._wrap_logic("name", "AGENT", name)

    def tool(self, name: str | None = None):
        return self._wrap_logic("name", "TOOL", name)

    def flow(self, name: str | None = None):
        return self._wrap_logic("name", "CHAIN", name)

    def retriever(self, name: str | None = None):
        return self._wrap_logic("name", "RETRIEVER", name)

    def embedding(self, name: str | None = None):
        return self._wrap_logic("model", "EMBEDDING", name)

    def reranker(self, name: str | None = None):
        return self._wrap_logic("model", "RERANKER", name)


tracer = DecoratorTracer()
