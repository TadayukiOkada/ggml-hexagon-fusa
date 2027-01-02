"""Compare the loopback server with test_cli's generated model and CLI results."""
from contextlib import closing
from http.client import HTTPConnection
import json
import socket
import subprocess
import time

import websocket


def check_server(binary, model, expected):
    host = '127.0.0.1'
    with socket.socket() as listener:
        listener.bind((host, 0))
        port = listener.getsockname()[1]

    def request(method, path, body=None, status=200):
        with closing(HTTPConnection(host, port, timeout=15)) as http:
            http.request(method, path, body)
            response = http.getresponse()
            data = response.read()
            if response.status != status:
                raise AssertionError(f'{path}: expected {status}, got {response.status}: {data!r}')
            return json.loads(data)

    def check_result(result, samples):
        fields = dict(expected[samples], samples=samples, is_mock=False)
        if any(result[key] != value for key, value in fields.items()):
            raise AssertionError(f'{model.name}, {samples} samples: expected {fields}, got {result}')

    def event(ws, name):
        message = json.loads(ws.recv())
        if message['type'] != name:
            raise AssertionError(f'expected {name}, got {message}')
        return message

    def connect():
        return closing(websocket.create_connection(f'ws://{host}:{port}/api/session',
                                                   http_no_proxy=[host], timeout=15))

    server = subprocess.Popen([binary, '-m', model, '--backend', 'cpu', '--threads', '2', '--port', str(port)])
    try:
        deadline = time.monotonic() + 30
        while True:
            if server.poll() is not None:
                raise AssertionError(f'server exited during startup ({server.returncode})')
            try:
                ready = request('GET', '/ready')
                break
            except ConnectionRefusedError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        if not ready['ready'] or ready['is_mock'] or ready['backend'] != 'cpu' or ready['model'] != str(model):
            raise AssertionError(f'unexpected server: {ready}')

        with connect() as ws:
            event(ws, 'session.ready')
            ws.send_binary(bytes(800))
            ws.send('{"type":"cancel"}')
            event(ws, 'session.cancelled')

        for samples in expected:
            pcm = bytes(2 * samples)
            with connect() as ws:
                event(ws, 'session.ready')
                request('POST', '/api/transcribe', pcm, status=503)
                ws.send_binary(pcm)
                ws.send('{"type":"stop"}')
                check_result(event(ws, 'result.final'), samples)
                event(ws, 'session.done')
            check_result(request('POST', '/api/transcribe', pcm), samples)
        print(f'{model.name}: WebSocket cancel, reconnect, busy REST and 399/400 sample results pass')
    finally:
        if server.poll() is None:
            server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
