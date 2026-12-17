"""V9.1 对象关联。输入只用已观测历史，补帧仅用于离线奖励。"""
import math
from collections import Counter
import numpy as np

MAX_GAP = 3
MAX_SPEED = 30.0
MAX_DT = .45

def consistent(a, b, dt, gap=False):
    """几何行 x,y,yaw,length,width。跳变切断关联，绝不跨 ID 猜测。"""
    if not 0 < dt <= MAX_DT:
        return False
    if any(abs(x-y) > max(.5, .5*max(x,y)) for x,y in zip(a[3:], b[3:])):
        return False
    if gap and abs(math.remainder(b[2]-a[2], 2*math.pi)) > .65:
        return False
    return math.hypot(a[0]-b[0], a[1]-b[1]) <= .2 + (12. if gap else MAX_SPEED)*dt


def link_observations(groups):
    """因果轨迹段号替代原始 ID 做查询，重复或非法 ID 不进入网络。"""
    last, serial = {}, 0
    result = {}
    for frame_no, (ts, group) in enumerate(sorted(groups.items())):
        seen = Counter(r.obs_id for r in group.dynamic_rows)
        group.track_ids = []
        links = {}
        for r in group.dynamic_rows:
            k = r.obs_id
            if not np.isfinite(k) or k < 0 or k != int(k) or seen[k] != 1:
                last.pop(k, None)
                continue
            pos = (r.center_x, r.center_y, r.heading, r.length, r.width)
            prev = last.get(k)
            if (prev and prev[0] == r.obs_type and frame_no-prev[1] <= MAX_GAP+1
                    and consistent(prev[3], pos, (ts.value-prev[2])*1e-9, frame_no-prev[1]>1)):
                track = prev[4]
            else:
                serial += 1
                track = serial
            last[k] = (r.obs_type, frame_no, ts.value, pos, track)
            group.track_ids.append(track)
            links[track] = r
        result[ts] = links
    return result


def prepare_frames(frames):
    """对同一 episode 内的短缺口插值。原始观测、监督真值均不回填。"""
    out, last = [], {}
    stats = Counter()
    for i, f in enumerate(frames):
        rows = np.asarray(f['reward_obstacles_global']).reshape(-1, 7)
        dyn = rows[rows[:,1] != 5]
        ids = Counter(row[0] for row in dyn)
        cur = dict(f, tracks={}, static=rows[rows[:,1]==5,2:], ambiguous=False, filled=set())
        out.append(cur)
        for row in dyn:
            k, typ = row[:2]
            if not np.isfinite(k) or k < 0 or k != int(k) or ids[k] != 1:
                cur['ambiguous'] = True
                stats['ambiguous_rows'] += 1
                last.pop(k, None)
                continue
            cur['tracks'][k] = row
            j = last.get(k)
            last[k] = i
            if j is None or not 1 < i-j <= MAX_GAP+1:
                continue
            a = out[j]['tracks'][k]
            dt = (f['timestamp_ns']-frames[j]['timestamp_ns'])*1e-9
            if typ != a[1] or not consistent(a[2:], row[2:], dt, True):
                continue
            if any(not g['obstacles_valid'] or g['ambiguous'] for g in out[j:i+1]):
                continue
            if any(not 0 < frames[t]['timestamp_ns']-frames[t-1]['timestamp_ns'] <= 150000000
                   for t in range(j+1,i+1)):
                continue
            # 只在缺口内插值，不跨缺失的整帧感知、不外推、不改输入。
            for g in out[j+1:i]:
                u = (g['timestamp_ns']-frames[j]['timestamp_ns'])/(dt*1e9)
                p = a + (row-a)*u
                p[4] = a[4]+math.remainder(row[4]-a[4], 2*math.pi)*u
                g['tracks'][k] = p
                g['filled'].add(k)
                stats['interpolated_object_frames'] += 1
    return out, stats


def pair_objects(first, last, footprint):
    """只有单端出现且按配置的速度上界无法进入自车包围圆的对象可以跳过。"""
    starts = list(first['static']) + list(last['static'])
    ends = starts.copy()
    a, b = first['tracks'], last['tracks']
    dt = (last['timestamp_ns']-first['timestamp_ns'])*1e-9
    dist = math.hypot(last['x']-first['x'], last['y']-first['y'])
    radius = math.hypot(max(footprint.front_to_reference_m,footprint.rear_to_reference_m),
                        footprint.width_m/2) + footprint.safety_margin_m
    flags = set()
    if first['ambiguous'] or last['ambiguous']:
        flags.add('ambiguous')
    for k in a.keys() | b.keys():
        if k in a and k in b:
            if a[k][1] != b[k][1]:
                flags.add('type')
                continue
            if not consistent(a[k][2:], b[k][2:], dt):
                flags.add('jump')
                continue
            starts.append(a[k][2:])
            ends.append(b[k][2:])
            if k in first['filled'] or k in last['filled']:
                flags.add('interpolated')
        else:
            f = first if k in a else last
            obj = f['tracks'][k]
            reach = radius + math.hypot(*obj[5:])/2 + dist + MAX_SPEED*max(dt,0) + .2
            if math.hypot(obj[2]-f['x'],obj[3]-f['y']) <= reach:
                flags.add('unresolved')
            else:
                flags.add('far_change')
    return np.asarray(starts).reshape(-1,5), np.asarray(ends).reshape(-1,5), flags
