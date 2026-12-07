"""Start an independent Windows runtime task with credentials transferred in memory."""
import argparse
import json
import os
from pathlib import Path
import secrets
import sys
import threading


def contain_child(process):
    """Close-on-host-death ownership for this runtime's OpenCode process tree."""
    import win32job
    handle=win32job.CreateJobObject(None,'')
    try:
        limits=win32job.QueryInformationJobObject(handle,win32job.JobObjectExtendedLimitInformation)
        limits['BasicLimitInformation']['LimitFlags']|=win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        win32job.SetInformationJobObject(handle,win32job.JobObjectExtendedLimitInformation,limits)
        win32job.AssignProcessToJobObject(handle,int(process._handle))
        return handle
    except BaseException:
        handle.Close()
        process.terminate()
        process.wait(timeout=15)
        raise


def _local_office_available():
    try:
        import winreg
        for progid in ('PowerPoint.Application', 'KWPP.Application'):
            try:
                with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, progid + r'\CLSID'):
                    return True
            except OSError:
                continue
    except Exception:
        pass
    return False


def receive(pipe_name, root):
    import win32file
    import win32pipe
    win32pipe.WaitNamedPipe(pipe_name,30000)
    handle=win32file.CreateFile(pipe_name,win32file.GENERIC_READ,0,None,win32file.OPEN_EXISTING,0,None)
    try:
        _,data=win32file.ReadFile(handle,8192)
        configuration=json.loads(data.decode('utf8'))
    finally:
        win32file.CloseHandle(handle)
    import subprocess
    env = os.environ.copy()
    app=root/'app'
    default_office_mode = configuration.get('office_mode') or ('local' if _local_office_available() else 'remote')
    env.update({'IMAGE2PPT_PRODUCT_TOKEN':configuration['business_token'],
        'IMAGE2PPT_OFFICE_WORKER_TOKEN':configuration['office_token'],
        'IMAGE2PPT_OFFICE_MODE':default_office_mode,
        'IMAGE2PPT_NODE':configuration['node'],
        'IMAGE2PPT_OPENCODE_BIN':str(app/'opencode.exe')})
    if configuration.get('deepseek_api_key'):
        env['DEEPSEEK_API_KEY'] = configuration['deepseek_api_key']
    moma_keys = configuration.get('moma_keys') or (
        [configuration['moma']] if configuration.get('moma') else []
    )
    moma_keys = [k.strip() for k in moma_keys if isinstance(k, str) and k.strip()]
    if moma_keys:
        env['MOMA_API_KEY'] = moma_keys[0]
        env['MOMA_API_KEYS'] = '\n'.join(moma_keys)
    agent_provider = configuration.get('agent_provider') or (
        'deepseek' if configuration.get('deepseek_api_key') else 'moma'
    )
    if agent_provider == 'opencode_go':
        env.update(
            IMAGE2PPT_AGENT_PROVIDER='opencode_go',
            IMAGE2PPT_AGENT_API_KEY=configuration['agent_api_key'],
            OPENCODE_GO_API_KEY=configuration['agent_api_key'],
            IMAGE2PPT_AGENT_MODEL=configuration.get('agent_model', 'hy4-flash-free'),
        )
    elif agent_provider == 'deepseek':
        ds_key = configuration.get('deepseek_api_key') or configuration.get('agent_api_key', '')
        env.update(
            IMAGE2PPT_AGENT_PROVIDER='deepseek',
            DEEPSEEK_API_KEY=ds_key,
            IMAGE2PPT_AGENT_API_KEY=ds_key,
            IMAGE2PPT_AGENT_MODEL=configuration.get('agent_model', 'deepseek-flash'),
        )
        if not configuration.get('opencode_go_api_key'):
            env.pop('OPENCODE_GO_API_KEY', None)
    else:
        env['IMAGE2PPT_AGENT_PROVIDER'] = 'moma'
        agent_model = configuration.get('agent_model', 'qwen/qwen3.8-max')
        env['IMAGE2PPT_AGENT_MODEL'] = agent_model
        env['PLANNER_MODEL'] = agent_model
        if not configuration.get('opencode_go_api_key'):
            env.pop('OPENCODE_GO_API_KEY', None)
    if configuration.get('review_provider'):
        env['IMAGE2PPT_REVIEW_PROVIDER'] = configuration['review_provider']
    if configuration.get('review_model'):
        env['IMAGE2PPT_REVIEW_MODEL'] = configuration['review_model']
    env['PYTHONPATH'] = str(app / 'services/product')
    with (root / 'business.log').open('a', encoding='utf8') as log:
        subprocess.run([sys.executable, '-m', 'product.runtime.launch', '--root', str(root / 'jobs'),
                        '--port', '8772', '--opencode-port', '14100'], env=env, cwd=app,
                       stdout=log, stderr=log, check=True, creationflags=subprocess.CREATE_NO_WINDOW)


def boot(root):
    import win32api
    import win32con
    import win32file
    import win32pipe
    import win32security
    import win32com.client
    import pywintypes
    configuration=json.load(sys.stdin)
    from product.office_host import compiler_runtime
    configuration['node'] = str(compiler_runtime()[1])
    token=win32security.OpenProcessToken(win32api.GetCurrentProcess(),win32con.TOKEN_QUERY)
    sid=win32security.GetTokenInformation(token,win32security.TokenUser)[0]
    user=win32security.LookupAccountSid(None,sid)
    username=user[1]+'\\'+user[0]
    descriptor=win32security.SECURITY_DESCRIPTOR()
    acl=win32security.ACL()
    acl.AddAccessAllowedAce(win32security.ACL_REVISION,win32con.GENERIC_ALL,sid)
    descriptor.SetSecurityDescriptorDacl(1,acl,0)
    attributes=pywintypes.SECURITY_ATTRIBUTES()
    attributes.SECURITY_DESCRIPTOR=descriptor
    nonce=secrets.token_hex(12)
    pipe_name='\\\\.\\pipe\\image2ppt-runtime-'+nonce
    pipe=win32pipe.CreateNamedPipe(pipe_name,win32pipe.PIPE_ACCESS_OUTBOUND,
        win32pipe.PIPE_TYPE_MESSAGE|win32pipe.PIPE_READMODE_MESSAGE|win32pipe.PIPE_WAIT,1,8192,8192,30000,attributes)
    scheduler=win32com.client.Dispatch('Schedule.Service');scheduler.Connect()
    definition=scheduler.NewTask(0)
    definition.RegistrationInfo.Description='Image2PPT isolated OpenCode runtime'
    definition.Principal.UserId=username
    definition.Principal.LogonType=3
    definition.Settings.Enabled=True
    definition.Settings.Hidden=True
    definition.Settings.ExecutionTimeLimit='PT0S'
    definition.Settings.DisallowStartIfOnBatteries=False
    definition.Settings.StopIfGoingOnBatteries=False
    action=definition.Actions.Create(0)
    action.Path=str(root/'venv/Scripts/pythonw.exe')
    action.Arguments='-m product.runtime.windows_host --root "'+str(root)+'" --receive "'+pipe_name+'"'
    action.WorkingDirectory=str(root/'app/services/product')
    name='Image2PPT-OpenCode-'+nonce[:8]
    task=scheduler.GetFolder('\\').RegisterTaskDefinition(name,definition,6,username,None,3)
    task.Run(None)
    errors=[]
    finished=threading.Event()
    def transfer():
        try:
            try:win32pipe.ConnectNamedPipe(pipe,None)
            except pywintypes.error as exc:
                if exc.winerror!=535:raise
            win32file.WriteFile(pipe,json.dumps(configuration).encode('utf8'))
            win32file.FlushFileBuffers(pipe)
        except Exception as exc:errors.append(type(exc).__name__)
        finally:finished.set()
    thread=threading.Thread(target=transfer,daemon=True);thread.start()
    try:
        if not finished.wait(45):raise TimeoutError('runtime task did not receive its bootstrap configuration')
        if errors:raise RuntimeError('runtime bootstrap '+errors[0])
    finally:
        win32file.CloseHandle(pipe)
    (root/'task.json').write_text(json.dumps({'task':name,'ports':[8772,14100]}),encoding='utf8')
    print(json.dumps({'task':name,'port':8772,'opencode_port':14100}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    parser.add_argument('--receive')
    options=parser.parse_args()
    root=Path(options.root).resolve()
    if options.receive:receive(options.receive,root)
    else:boot(root)
