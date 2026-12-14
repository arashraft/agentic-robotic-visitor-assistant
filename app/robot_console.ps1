# Integrated visitor assistant, preserving the existing laptop heartbeat sender.
# Round-trip heartbeat. Brief gaps pause motion; the session stays open.
param(
    [double]$Distance=2.0, [switch]$Observe, [switch]$Stationary, [switch]$PushToTalk,
    [switch]$SoloTest, [string]$VisitorName="Maya",
    [ValidateSet("zed","realsense")][string]$FaceSource="zed",
    [ValidateSet("none","arash","fallah","both")][string]$AvailableSupervisors="none",
    [string]$JetsonIP="192.168.1.220",
    [string]$RobotUser="arash"
)
$ErrorActionPreference="Stop"
if ($RobotUser -notmatch '^[a-zA-Z_][a-zA-Z0-9_-]*$') { throw "Invalid RobotUser" }
$ip=$null
if (-not [System.Net.IPAddress]::TryParse($JetsonIP,[ref]$ip) -or $ip.AddressFamily -ne [System.Net.Sockets.AddressFamily]::InterNetwork) { throw "JetsonIP must be an IPv4 address" }
if ([double]::IsNaN($Distance) -or [double]::IsInfinity($Distance) -or $Distance -lt 1.2 -or $Distance -gt 3.0) { throw "Distance must be 1.2 to 3.0 m" }
if ($Stationary -and $Observe) { throw "Choose -Stationary for conversation or -Observe for camera gestures." }
if ($VisitorName -notmatch '^[A-Za-z][A-Za-z -]{0,39}$') { throw "VisitorName must use 1-40 letters, spaces or hyphens." }
if ($SoloTest -and $Observe) { throw "SoloTest is for conversation; use Stationary or the moving run." }
if ($PushToTalk) { throw "This audio adapter listens automatically. Use /pause and /retry in stationary audio." }
if ($Stationary -or $Observe) {
    $stationaryRemote="bash /mnt/nvme/projects/go1_langgraph/go1_fast_robot_r1/run.sh audio --available $AvailableSupervisors --switch-model"
    if ($SoloTest) {
        $stationaryRemote += " --name '$VisitorName'"
        Write-Host "SOLO TEST: visitor=$VisitorName. /staff arash switches to supervisor; /visitor switches back. No embeddings are used or written in stationary audio."
    }
    if ($Observe) { $stationaryRemote="/usr/bin/python3 /mnt/nvme/projects/go1_ros_people_v1/visitor_assistant_demo/stationary_gesture_test.py" }
    if ($Observe) { Write-Host "Camera-only palm/wave observation. No robot driver, navigation or conversation." }
    else { Write-Host "Spoken conversation. Manual supervisor role handoff; availability=$AvailableSupervisors; no navigation or camera." }
    & ssh.exe -tt -o ServerAliveInterval=5 -o ServerAliveCountMax=6 "$RobotUser@$JetsonIP" $stationaryRemote
    exit $LASTEXITCODE
}
$token=[Guid]::NewGuid().ToString("N")
$inv=[System.Globalization.CultureInfo]::InvariantCulture
$ds=$Distance.ToString($inv); $followMode="move"
$remote="bash /mnt/nvme/projects/go1_langgraph/go1_fast_robot_r1/robot_remote.sh $token $ds $followMode $FaceSource $AvailableSupervisors"
if ($SoloTest) {
    $remote += " solo '$VisitorName'"
    Write-Host "SOLO TEST: visitor=$VisitorName. Follow the spoken role prompts. The run uses a private copy of the gallery; original names and enrollment are preserved."
}
$endpoint=New-Object System.Net.IPEndPoint($ip,41001)
function New-HeartbeatSocket {
    # Bind explicitly, use unconnected SendTo, and disable Windows UDP reset
    # reporting for ICMP replies while the remote listener is not yet running.
    $s=New-Object System.Net.Sockets.Socket([System.Net.Sockets.AddressFamily]::InterNetwork,[System.Net.Sockets.SocketType]::Dgram,[System.Net.Sockets.ProtocolType]::Udp)
    try {
        $s.Bind((New-Object System.Net.IPEndPoint([System.Net.IPAddress]::Any,0)))
        $s.SendTimeout=100
        [void]$s.IOControl([int]-1744830452,[byte[]](0,0,0,0),$null)
        return $s
    } catch { $s.Dispose(); throw }
}
$log=Join-Path $PSScriptRoot ("go1_visitor_sender_"+(Get-Date -Format 'yyyyMMdd_HHmmss')+".log")
function Record-Sender([string]$message) {
    $line=(Get-Date -Format o)+" "+$message
    Add-Content -LiteralPath $log -Value $line
    Write-Host $line
}
$psi=New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName="ssh.exe"
$psi.Arguments="-tt -o ServerAliveInterval=5 -o ServerAliveCountMax=6 $RobotUser@$JetsonIP `"$remote`""
$psi.UseShellExecute=$false
$proc=New-Object System.Diagnostics.Process
$proc.StartInfo=$psi
$socket=$null; $started=$false; [long]$sequence=0; [long]$failures=0
$clock=[System.Diagnostics.Stopwatch]::StartNew()
$lastTick=-1.0; $maxGap=0.0; $challenge=""; $lastReply=-1.0; $nextReport=5.0; [long]$replies=0
$receiveBuffer=New-Object byte[] 256
try {
    $socket=New-HeartbeatSocket
    Record-Sender "SENDER_START endpoint=$JetsonIP`:41001 follow_distance=$ds mode=$followMode period=50ms"
    Write-Host "Already-standing robot. Soft area [-1,4,-2,2]; clear hard area [-2,5,-3,3]. Navigation collision checks apply."
    Write-Host "Waiting moves near the center and scans forward. Palm/wave starts a conversation; goodbye resumes search. Keep this window open; Ctrl+C stops movement."
    $started=$proc.Start()
    while (-not $proc.HasExited) {
        $now=$clock.Elapsed.TotalSeconds
        if ($lastTick -ge 0) {
            $gap=$now-$lastTick
            $maxGap=[Math]::Max($maxGap,$gap)
            if ($gap -gt 0.30) {
                $challenge=""
                Record-Sender "LAPTOP_SCHEDULER_GAP seconds=$gap; reacquiring round trip, session retained"
            }
        }
        $lastTick=$now
        $sequence++
        $bytes=[System.Text.Encoding]::ASCII.GetBytes("${token}:${sequence}:$challenge")
        try {
            [void]$socket.SendTo($bytes,$endpoint)
            for ($n=0; $n -lt 64 -and $socket.Available -gt 0; $n++) {
                [System.Net.EndPoint]$replyPeer=New-Object System.Net.IPEndPoint([System.Net.IPAddress]::Any,0)
                $count=$socket.ReceiveFrom($receiveBuffer,[ref]$replyPeer)
                if ($replyPeer.Address.Equals($ip) -and $replyPeer.Port -eq 41001) {
                    $text=[System.Text.Encoding]::ASCII.GetString($receiveBuffer,0,$count)
                    if ($text -match ("^"+$token+":Q:([0-9a-f]{32})$")) {
                        $challenge=$Matches[1]; $lastReply=$clock.Elapsed.TotalSeconds; $replies++
                    }
                }
            }
        } catch {
            $failure=$_.Exception.GetBaseException()
            if ($failure -isnot [System.Net.Sockets.SocketException]) { throw }
            $failures++
            Record-Sender "UDP_SEND_ERROR code=$($failure.NativeErrorCode) socket=$($failure.SocketErrorCode) seq=$sequence message=$($failure.Message)"
            # Bridge brakes by 0.60 s; a gap >=3 s requires an explicit --resume.
            $socket.Dispose(); $socket=New-HeartbeatSocket; $challenge=""
        }
        if ($now -ge $nextReport) {
            $replyAge="none"; if ($lastReply -ge 0) { $replyAge=($now-$lastReply).ToString("F3",$inv) }
            Record-Sender "ROUND_TRIP replies=$replies reply_age_s=$replyAge sends=$sequence errors=$failures max_loop_gap_s=$maxGap"
            $nextReport=$now+5.0
        }
        Start-Sleep -Milliseconds 50
    }
    Record-Sender "SSH_EXIT code=$($proc.ExitCode) sends_attempted=$sequence errors=$failures max_loop_gap_s=$maxGap"
} finally {
    if ($null -ne $socket) { $socket.Dispose() }
    # Only terminate the SSH child created by this script, never other sessions.
    if ($started -and -not $proc.HasExited) { $proc.Kill(); [void]$proc.WaitForExit(1000) }
    $proc.Dispose()
    Write-Host "Laptop heartbeat stopped. Sender log: $log"
}
