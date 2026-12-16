@echo off
setlocal
title Pelatih Presentasi - SSH
rem Pada share rumah Windows, gunakan alamat dan nama pengguna dari UNC.
set "APP_PATH=%~dp0"
echo Biarkan jendela ini terbuka selama latihan. Tekan Ctrl+C untuk memutus koneksi.
powershell.exe -NoProfile -Command ^
  "$target = $env:PELATIH_SSH;" ^
  "if (!$target -and $env:APP_PATH.StartsWith('\\')) { $parts = $env:APP_PATH.Split('\'); $target = $parts[3] + '@' + $parts[2] };" ^
  "if (!$target) { $target = Read-Host 'Alamat SSH (user@server)' };" ^
  "if ($target -notmatch '^[\w.][\w.-]*@[\w.][\w.-]*$') { throw 'Alamat SSH tidak valid.' };" ^
  "$url = 'http://127.0.0.1:8020';" ^
  "$tunnel = Start-Process -FilePath ssh.exe -NoNewWindow -PassThru -ArgumentList '-NT','-o','ExitOnForwardFailure=yes','-L','127.0.0.1:8020:127.0.0.1:8020',$target;" ^
  "while (!$tunnel.HasExited) {" ^
  "  Start-Sleep -Milliseconds 600;" ^
  "  try { $app = Invoke-RestMethod ($url + '/engine') -TimeoutSec 2 } catch { continue };" ^
  "  if ($null -ne $app.available -and !$tunnel.HasExited) { Start-Process $url; $tunnel.WaitForExit(); break }" ^
  "}; exit $tunnel.ExitCode"
if errorlevel 1 pause
