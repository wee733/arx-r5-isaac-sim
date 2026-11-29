# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""Exercise owned teaching process cleanup with CPU-only subprocesses."""

import errno
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from helpers import load_script

runner = load_script('demos/run_door_expert.py', 'door_expert_runner')


def test_port_preflight_accepts_fresh_and_time_wait_but_refuses_live_listener():
    """Exercise the real kernel lifecycle that broke sequential teachers."""
    tcp_table = Path('/proc/net/tcp')
    if not tcp_table.is_file():
        pytest.skip('Linux TCP TIME_WAIT evidence is unavailable')
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    runner.assert_port_available(port)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(('127.0.0.1', port))
        listener.listen(1)
        with pytest.raises(OSError) as error:
            runner.assert_port_available(port)
        assert error.value.errno == errno.EADDRINUSE
        # The refused preflight must leave the live listener serving normally.
        with socket.create_connection(('127.0.0.1', port), timeout=1) as client:
            peer, _ = listener.accept()
            with peer:
                peer.shutdown(socket.SHUT_WR)  # Server actively closes first.
                assert client.recv(1) == b''
                client.close()  # Complete the FIN handshake on both ends.
    deadline = time.monotonic() + 1
    time_wait = False
    while time.monotonic() < deadline:
        time_wait = any(
            row.split()[1].endswith(f':{port:04X}') and row.split()[3] == '06'
            for row in tcp_table.read_text().splitlines()[1:]
        )
        if time_wait:
            break
        time.sleep(.01)
    assert time_wait, 'test must produce an actual server-side TIME_WAIT socket'
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as unshared_probe:
        with pytest.raises(OSError) as error:
            unshared_probe.bind(('127.0.0.1', port))
        assert error.value.errno == errno.EADDRINUSE  # Reproduces the old bug.
    runner.assert_port_available(port)
    # A real replacement listener also binds, matching HTTPServer's rule.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as replacement:
        replacement.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        replacement.bind(('127.0.0.1', port))
        replacement.listen(1)


def alive(pid):
    status = Path(f'/proc/{pid}/stat')
    return status.is_file() and status.read_text().split()[2] != 'Z'


def wait_file(path, *, timeout=3):
    deadline = time.monotonic() + timeout
    while not path.is_file() and time.monotonic() < deadline:
        time.sleep(.02)
    assert path.is_file()
    return int(path.read_text())


def test_cleanup_kills_workers_after_leader_exit_but_keeps_unrelated_group(tmp_path):
    pid_file = tmp_path / 'worker.pid'
    unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'],
                                 start_new_session=True)
    leader = subprocess.Popen([
        sys.executable, '-c',
        'import subprocess,sys; from pathlib import Path; '
        'child=subprocess.Popen([sys.executable,"-c","import time; time.sleep(30)"]); '
        'Path(sys.argv[1]).write_text(str(child.pid))', str(pid_file),
    ], start_new_session=True)
    try:
        worker_pid = wait_file(pid_file)
        assert leader.wait(timeout=3) == 0
        assert alive(worker_pid)
        runner.terminate_owned_group(leader, grace_s=.1)
        deadline = time.monotonic() + 3
        while alive(worker_pid) and time.monotonic() < deadline:
            time.sleep(.02)
        assert not alive(worker_pid)
        assert unrelated.poll() is None
    finally:
        runner.terminate_owned_group(leader, grace_s=.1)
        runner.terminate_owned_group(unrelated, grace_s=.1)


def test_collector_failure_requests_owned_shutdown_and_preserves_evidence(tmp_path, monkeypatch):
    teacher_script = tmp_path / 'teacher.py'
    teacher_script.write_text('''
import json,sys,threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
output=Path(sys.argv[1]);port=int(sys.argv[2])
state={'ok':True,'images':{'wrist':str(output/'0000_wrist.png')},'runtime':{'profile':'cpu_test'}}
class Handler(BaseHTTPRequestHandler):
 def do_POST(self):
  request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
  if request['op']=='end':
   (output/'candidate_test'/'episode.json').write_text(json.dumps({'success':False,'frames':0,'review_status':'pending'}))
  data=json.dumps(state).encode();self.send_response(200);self.end_headers();self.wfile.write(data)
  if request['op']=='shutdown':threading.Thread(target=server.shutdown).start()
 def log_message(self,*args):pass
server=HTTPServer(('127.0.0.1',port),Handler)
print('TEACHING_READY '+json.dumps(state),flush=True)
server.serve_forever()
''')
    collector_script = tmp_path / 'collector.py'
    collector_script.write_text('''
import json,subprocess,sys
from pathlib import Path
output=Path(sys.argv[1]);name=sys.argv[2]
episode=output/name;episode.mkdir();(episode/'failure.txt').write_text('physical attempt retained')
child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'])
(output/'worker.pid').write_text(str(child.pid))
raise SystemExit(7)
''')
    output = tmp_path / 'attempt'
    with socket.socket() as port_socket:
        port_socket.bind(('127.0.0.1', 0))
        port = port_socket.getsockname()[1]
    args = SimpleNamespace(
        scene=tmp_path / 'source.usd', output_root=output, name='candidate_test',
        simulation_python=Path(sys.executable), port=port,
        edge_height=.96, edge_yaw=150, edge_pregrasp_distance=.20,
        retreat_distance=.08, edge_x=.743, final_angle=30,
        gripper_force=60, gripper_stiffness=3000, mimic_frequency=0,
        behavior_family='edge_regrasp',
        ready_timeout_s=3, timeout_s=3, encode_failed=False,
    )
    def prepare(unused_args, unused_environment):
        (output / 'scene.usd').write_text('CPU fixture')
        (output / 'scene.json').write_text('{}')
    monkeypatch.setattr(runner, 'prepare_scene', prepare)
    real_start = runner.start_logged_process
    processes = []
    def start(command, log_path, environment):
        script = str(command[1])
        if script.endswith('door_teach_session.py'):
            command = [sys.executable, teacher_script, output, port]
        elif script.endswith('collect_door_upright.py'):
            command = [sys.executable, collector_script, output, args.name]
        else:
            raise AssertionError('failed encoding should not run by default')
        process = real_start(command, log_path, environment)
        processes.append(process)
        return process
    monkeypatch.setattr(runner, 'start_logged_process', start)
    try:
        assert runner.collect_expert(args, runner.clean_environment(), {'profile': 'cpu_test'}) == 1
        report = json.loads((output / 'expert_run.json').read_text())
        assert report['collector_returncode'] == 7
        assert report['shutdown']['requested']
        assert report['shutdown']['failed_episode_finalized']
        assert report['shutdown']['process_returncode'] == 0
        assert not report['success'] and report['review_status'] == 'pending'
        assert (output / args.name / 'failure.txt').read_text() == 'physical attempt retained'
        worker_pid = wait_file(output / 'worker.pid')
        deadline = time.monotonic() + 3
        while alive(worker_pid) and time.monotonic() < deadline:
            time.sleep(.02)
        assert not alive(worker_pid)
        assert all(process.poll() is not None for process in processes)
    finally:
        for process in processes:
            runner.terminate_owned_group(process, grace_s=.1)


@pytest.mark.parametrize('scenario', ['complete', 'default_cli', 'continuity_cli', 'missing_trajectory', 'teacher_exit'])
def test_success_requires_artifacts_and_a_live_teacher_until_owned_shutdown(tmp_path, monkeypatch, scenario):
    teacher_script = tmp_path / 'teacher.py'
    teacher_script.write_text('''
import json,sys,threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
output=Path(sys.argv[1]);port=int(sys.argv[2])
state={'ok':True,'images':{'wrist':str(output/'0000_wrist.png')}}
class Handler(BaseHTTPRequestHandler):
 def do_POST(self):
  request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
  data=json.dumps(state).encode();self.send_response(200);self.end_headers();self.wfile.write(data)
  if request['op'] in ('shutdown','crash'):threading.Thread(target=server.shutdown).start()
 def log_message(self,*args):pass
server=HTTPServer(('127.0.0.1',port),Handler)
print('TEACHING_READY '+json.dumps(state),flush=True)
server.serve_forever()
(output/'teacher_exited').write_text('0')
''')
    collector_script = tmp_path / 'collector.py'
    collector_script.write_text('''
import json,sys,time,urllib.request
from pathlib import Path
output=Path(sys.argv[1]);name=sys.argv[2];scenario=sys.argv[3];port=int(sys.argv[4])
if scenario in ('default_cli','continuity_cli'):(output/'collector_argv.json').write_text(json.dumps(sys.argv[5:]))
episode=output/name;episode.mkdir()
(episode/'episode.json').write_text(json.dumps({'success':True,'frames':2,'review_status':'pending'}))
if scenario!='missing_trajectory':(episode/'trajectory.npz').write_bytes(b'encoder fixture')
if scenario=='teacher_exit':
 request=urllib.request.Request(f'http://127.0.0.1:{port}',data=b'{"op":"crash"}',headers={'Content-Type':'application/json'})
 urllib.request.urlopen(request,timeout=3).read()
 while not (output/'teacher_exited').is_file():time.sleep(.02)
 time.sleep(.1)
''')
    encoder_script = tmp_path / 'encoder.py'
    encoder_script.write_text('''
import sys
from pathlib import Path
episode=Path(sys.argv[1])
assert (episode.parent/'teacher_exited').is_file(), 'encoding must follow simulator shutdown'
for name in ('wrist.mp4','overview.mp4','review.mp4'):(episode/name).write_bytes(b'encoded fixture')
''')
    output = tmp_path / 'attempt'
    with socket.socket() as port_socket:
        port_socket.bind(('127.0.0.1', 0))
        port = port_socket.getsockname()[1]
    args = SimpleNamespace(
        scene=tmp_path / 'source.usd', output_root=output, name='candidate_test',
        simulation_python=Path(sys.executable), port=port,
        edge_height=.96, edge_yaw=150, edge_pregrasp_distance=.20,
        retreat_distance=.08, edge_x=.743, final_angle=30,
        gripper_force=60, gripper_stiffness=3000, mimic_frequency=0,
        behavior_family='edge_regrasp',
        ready_timeout_s=3, timeout_s=3, encode_failed=False,
    )
    monkeypatch.setattr(runner, 'prepare_scene', lambda *unused: None)
    real_start = runner.start_logged_process
    processes = []
    def start(command, log_path, environment):
        script = str(command[1])
        if script.endswith('door_teach_session.py'):
            command = [sys.executable, teacher_script, output, port]
        elif script.endswith('collect_door_upright.py'):
            forwarded = list(map(str, command[2:]))
            command = [sys.executable, collector_script, output, args.name, scenario, port, *forwarded]
        elif script.endswith('encode_door_attempt.py'):
            assert scenario != 'missing_trajectory'
            command = [sys.executable, encoder_script, output / args.name]
        else:
            raise AssertionError(command)
        process = real_start(command, log_path, environment)
        processes.append(process)
        return process
    monkeypatch.setattr(runner, 'start_logged_process', start)
    try:
        if scenario in ('default_cli', 'continuity_cli'):
            # Exercise actual argument parsing and collect_expert's launched
            # collector argv, replacing only simulator/encoder subprocesses.
            from arx_door import runtime
            args.scene.write_text('CPU scene fixture')
            args.scene.with_suffix('.json').write_text('{}')
            monkeypatch.setattr(runner.os, 'environ', runner.os.environ.copy())
            monkeypatch.setitem(runner.os.environ, 'ARX_DOOR_EXPERT_CLEAN_RUNTIME', '1')
            monkeypatch.setattr(runner, 'simulation_python', lambda unused: Path(sys.executable).absolute())
            monkeypatch.setattr(runtime, 'runtime_provenance', lambda: {})
            monkeypatch.setattr(runtime, 'validate_runtime', lambda unused: 'cpu_test')
            monkeypatch.setattr(runtime, 'simulation_environment', lambda: runner.os.environ.copy())
            argv = [
                'run_door_expert.py', '--scene', str(args.scene), '--output-root', str(output),
                '--name', args.name, '--port', str(port), '--ready-timeout-s', '3', '--timeout-s', '3',
            ]
            if scenario == 'continuity_cli':
                argv.append('--unlock-command-continuity')
            monkeypatch.setattr(sys, 'argv', argv)
            code = runner.main()
        else:
            code = runner.collect_expert(args, runner.clean_environment(), {'profile': 'cpu_test'})
        report = json.loads((output / 'expert_run.json').read_text())
        assert report['physical_success'] is True
        assert report['review_status'] == 'pending'
        assert report['success'] == (scenario in ('complete', 'default_cli', 'continuity_cli'))
        assert code == (0 if scenario in ('complete', 'default_cli', 'continuity_cli') else 1)
        if scenario in ('default_cli', 'continuity_cli'):
            received = json.loads((output / 'collector_argv.json').read_text())
            # A005's physically validated edge geometry and final-angle margin
            # must reach the collector; checking parser constants is insufficient.
            expected = {'edge_height': 1.01, 'edge_yaw': 160, 'edge_x': .740, 'final_angle': 33}
            for parameter, value in expected.items():
                option = '--' + parameter.replace('_', '-')
                assert float(received[received.index(option) + 1]) == value
                assert report['parameters'][parameter] == value
            assert ('--unlock-command-continuity' in received) == (scenario == 'continuity_cli')
            assert report['parameters']['unlock_command_continuity'] == (scenario == 'continuity_cli')
        if scenario == 'missing_trajectory':
            assert not report['video_encoded'] and report['failure_stage'] == 'encoding'
        elif scenario == 'teacher_exit':
            assert report['shutdown']['premature_exit']
            assert not report['shutdown']['requested']
        else:
            assert report['shutdown']['requested'] and report['video_encoded']
        assert all(process.poll() is not None for process in processes)
    finally:
        for process in processes:
            runner.terminate_owned_group(process, grace_s=.1)
