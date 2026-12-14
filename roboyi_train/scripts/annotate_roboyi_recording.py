"""Add time, commanded/measured velocities and reset counts to a recorded rollout."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess


def ass_time(seconds):
    centiseconds = round(seconds * 100)
    return f'{centiseconds // 360000}:{centiseconds // 6000 % 60:02d}:{centiseconds // 100 % 60:02d}.{centiseconds % 100:02d}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    summary = json.loads((directory / 'summary.json').read_text())
    engine = summary.get('engine', 'Isaac Lab')
    robot_name = summary.get('robot_name', 'Roboyi')
    iteration = summary.get('checkpoint_iteration', 5000)
    telemetry = directory / 'commands_and_motion.csv'
    if not telemetry.exists() and engine == 'MuJoCo':
        import numpy as np

        trajectory = np.load(directory / 'trajectory.npz')
        with telemetry.open('w', newline='') as stream:
            fields = ['time_s', 'phase', 'command_vx', 'command_vy', 'command_wz',
                      'actual_vx', 'actual_vy', 'actual_wz', 'x', 'y', 'height',
                      'tilt_deg', 'reset_after_step']
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            previous_episode = 0
            for index, seconds in enumerate(trajectory['time']):
                segment = next((s for s in summary['segments'] if seconds < s['end_s'] - 1e-9),
                               summary['segments'][-1])
                cmd = trajectory['command'][index]
                vel = trajectory['base_velocity'][index]
                pos = trajectory['base_pos'][index]
                episode = int(trajectory['episode'][index])
                writer.writerow(dict(zip(fields, [
                    seconds, segment.get('label', ''), *cmd, vel[3], vel[4], vel[2],
                    *pos, float(np.degrees(trajectory['tilt_rad'][index])), episode - previous_episode,
                ])))
                previous_episode = episode
    with (directory / 'commands_and_motion.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    duration = float(summary['simulated_seconds'])
    raw = directory / 'rl-video-step-0.mp4'
    output = directory / summary.get('video_name', 'roboyi_mujoco_walk_turn_60s.mp4' if engine == 'MuJoCo' else 'roboyi_walk_turn_60s.mp4')
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,r_frame_rate,nb_frames,duration', '-of', 'json', str(raw)
    ], text=True))['streams'][0]
    width, height = int(probe['width']), int(probe['height'])
    header = f'''[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Title,Noto Sans CJK SC,27,&H00FFFFFF,&H00FFFFFF,&H00101010,&H90000000,-1,0,0,0,100,100,0,0,1,2,1,7,24,24,20,1
Style: Info,Noto Sans CJK SC,23,&H00FFFFFF,&H00FFFFFF,&H00101010,&H90000000,0,0,0,0,100,100,0,0,1,2,1,7,24,24,64,1
Style: Footer,Noto Sans CJK SC,21,&H00FFFFFF,&H00FFFFFF,&H00101010,&H90000000,0,0,0,0,100,100,0,0,1,2,1,1,24,24,18,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''
    events = [
        f'Dialogue: 0,{ass_time(0)},{ass_time(duration)},Title,,0,0,0,,{robot_name} | {engine} | model_{iteration}',
        f'Dialogue: 0,{ass_time(0)},{ass_time(duration)},Footer,,0,0,0,,绿色箭头：指令速度    蓝色箭头：实际速度    |    正常速度 1× / 50 fps',
    ]
    bins = {}
    for row in rows:
        index = int(round(float(row['time_s']) * 50)) // 25
        bins.setdefault(index, []).append(row)
    resets = 0
    for index, samples in bins.items():
        start = index * .5
        end = min(start + .5, duration)
        first = samples[0]
        phase = '左转' if float(first['command_wz']) > 0 else '右转' if float(first['command_wz']) < 0 else '直行'
        vx = statistics.mean(float(row['actual_vx']) for row in samples)
        wz = statistics.mean(float(row['actual_wz']) for row in samples)
        resets += sum(int(row['reset_after_step']) for row in samples)
        text = (f'{start:04.1f} / {duration:.1f} s    {phase}'
                f'\\N指令：vx = {float(first["command_vx"]):.2f} m/s    wz = {float(first["command_wz"]):+.2f} rad/s'
                f'\\N实际：vx = {vx:+.2f} m/s    wz = {wz:+.2f} rad/s    重置次数：{resets}')
        events.append(f'Dialogue: 0,{ass_time(start)},{ass_time(end)},Info,,0,0,0,,{text}')
    captions = directory / 'telemetry.ass'
    captions.write_text(header + '\n'.join(events) + '\n')
    escaped = str(captions).replace('\\', '\\\\').replace(':', '\\:').replace("'", "\\'")
    subprocess.run([
        'ffmpeg', '-hide_banner', '-loglevel', 'warning', '-y', '-i', str(raw),
        '-vf', f"ass=filename='{escaped}'", '-t', str(duration),
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p',
        '-threads', '4', '-filter_threads', '2', '-movflags', '+faststart', str(output)
    ], check=True)
    phase_metrics = []
    start = 0.0
    for segment in summary['segments']:
        end = float(segment['end_s'])
        samples = [row for row in rows if start <= float(row['time_s']) < end]
        if samples:
            phase_metrics.append({
                'start_s': start, 'end_s': end, 'command_vx': segment['vx'], 'command_wz': segment['wz'],
                'mean_actual_vx': statistics.mean(float(row['actual_vx']) for row in samples),
                'mean_actual_wz': statistics.mean(float(row['actual_wz']) for row in samples),
                'resets': sum(int(row['reset_after_step']) for row in samples),
            })
        start = end
    summary.update({'raw_video_probe': probe, 'annotated_video': str(output), 'phase_metrics': phase_metrics})
    (directory / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({'video': str(output), 'seconds': duration, 'resets': summary['resets'], 'phases': phase_metrics}, ensure_ascii=False))


if __name__ == '__main__':
    main()
