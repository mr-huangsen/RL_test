"""V9.1 场景统计、任务筛选和训练集分层抽样。"""
from collections import Counter
import numpy as np
from .feature_layout import (STATIC_OBSTACLE_SLICE, STATIC_OBSTACLE_COUNT,
    DYNAMIC_OBSTACLE_HISTORY_SLICE, DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_HISTORY_STEPS)

TASKS = dict(bc='bc_valid', prediction='prediction_valid', rl='reward_valid')


def task_indices(arrays, split, task):
    valid = arrays['splits'] == split
    field = TASKS[task]
    if field in arrays:
        valid &= arrays[field]
    elif task == 'prediction':
        valid &= arrays['dynamic_obstacle_action_masks'].any(axis=(1,2))
    if task == 'rl':
        valid &= np.isfinite(arrays['rewards'])
    return np.flatnonzero(valid)


def describe_scenes(arrays):
    """沿用评估的运动分类，按当前可见目标与未来监督可用性细分。"""
    from .evaluation import classify_test_scenes
    obs = arrays['observations']
    n = len(obs)
    masks = classify_test_scenes(obs, arrays['trajectory_xy_actions'])
    motion = np.full(n, '', dtype='U14')
    for label, values in masks.items():
        if label.startswith('motion:'):
            motion[values] = label.split(':')[1]
    static = obs[:, STATIC_OBSTACLE_SLICE].reshape(n, STATIC_OBSTACLE_COUNT, -1)
    dynamic = obs[:, DYNAMIC_OBSTACLE_HISTORY_SLICE].reshape(
        n, DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_HISTORY_STEPS, -1)[:,:,-1,:]
    def nearest(rows):
        return np.where(rows[:,:,-1]>.5, np.linalg.norm(rows[:,:,:2],axis=-1), np.inf).min(1)
    ds, dd = nearest(static), nearest(dynamic)
    pred = arrays['prediction_valid']
    context = np.select([pred & (dd<=5), pred, np.isfinite(dd), ds<=2, np.isfinite(ds)],
                        ['dynamic_near','dynamic_other','dynamic_unlabeled','static_near','static_other'],
                        default='no_object')
    context[~arrays['bc_valid']] = 'missing_input'
    arrays['scene_motion'] = motion
    arrays['scene_context'] = context
    arrays['scene_stratum'] = np.char.add(np.char.add(context, '/'), motion)


def scene_report(arrays):
    if 'scene_motion' not in arrays:
        describe_scenes(arrays)
    lengths = arrays['dynamic_obstacle_action_masks'].sum(axis=-1).max(axis=1)
    splits = {}
    for split in ('train','validation','test','all'):
        select = np.ones(len(lengths),bool) if split=='all' else arrays['splits']==split
        split_data = {}
        for task in ('all', *TASKS):
            use = select if task=='all' else select & arrays[TASKS[task]]
            row = {'rows': int(use.sum()), 'episodes': int(len(np.unique(arrays['episode_ids'][use]))),
                   'dynamic_rows': int(arrays['prediction_valid'][use].sum()),
                   'future_points_at_least': {str(k):int((lengths[use]>=k).sum()) for k in (1,10,20,30)}}
            for name in ('motion','context','stratum'):
                row[name] = dict(Counter(arrays['scene_'+name][use].tolist()))
            split_data[task] = row
        splits[split] = split_data
    return splits


class SceneSampler:
    """按场景频数的平方根分配样本，限制稀有组放大倍数，组内无放回循环。"""
    def __init__(self, labels, seed, max_ratio=3.):
        if not len(labels) or not np.isfinite(max_ratio) or max_ratio < 1:
            raise ValueError('Empty training pool or invalid sampling cap')
        self.rng = np.random.default_rng(seed)
        self.names, inv, counts = np.unique(labels,return_inverse=True,return_counts=True)
        self.groups = [np.flatnonzero(inv==i) for i in range(len(counts))]
        self.offsets = np.array(counts)
        natural = counts / counts.sum()
        weights = np.sqrt(counts)
        target = weights / weights.sum()
        # 把超过上限的概率按原分布回填给其他组，任何单组不超过 cap。
        limit = natural*max_ratio
        target = np.minimum(target,limit)
        if target.sum()<1 and max_ratio>1:
            target += (1-target.sum())*(limit-target)/(limit-target).sum()
        self.probs = target / target.sum()

    def draw(self, size):
        if size <= 0:
            raise ValueError('Batch size must be positive')
        cuts = np.cumsum(self.probs)
        cuts[-1] = 1.
        groups = np.searchsorted(cuts,(np.arange(size)+self.rng.random())/size,side='right')
        result = []
        for i,n in enumerate(np.bincount(groups,minlength=len(self.groups))):
            pool = self.groups[i]
            while n:
                if self.offsets[i] == len(pool):
                    self.rng.shuffle(pool)
                    self.offsets[i] = 0
                start = self.offsets[i]
                take = min(n, len(pool)-start)
                result.extend(pool[start:start+take])
                self.offsets[i] += take
                n -= take
        return self.rng.permutation(np.asarray(result,dtype=np.int64))


class SceneBatches:
    def __init__(self, sampler, count, batch_size):
        self.sampler, self.count, self.batch_size = sampler, count, batch_size

    def __iter__(self):
        for pos in range(0,self.count,self.batch_size):
            yield self.sampler.draw(min(self.batch_size,self.count-pos)).tolist()

    def __len__(self):
        return (self.count+self.batch_size-1)//self.batch_size


def make_sampler(arrays, indices, mode, seed, cap):
    if not len(indices):
        raise ValueError('No eligible rows for training')
    if mode == 'uniform' or (mode == 'auto' and 'scene_stratum' not in arrays):
        return None
    if 'scene_stratum' not in arrays:
        raise ValueError('Stratified sampling needs a V9.1 dataset')
    return SceneSampler(arrays['scene_stratum'][indices], seed, cap)
