"""Simulation-clock RGB sampling, independent of feedback/control stepping."""
RGB_HZ = 5
POLICY = 'simulation_grid_5hz_v1'
PERIOD_NS = 200_000_000
MAX_LATENESS_NS = 50_000_000
MAX_IMAGE_STATE_SKEW_NS = 33_333_334


def normalize_sampling(capture):
    # Old drafts had a hard-coded min_fps=30. New runs adopt the explicit user
    # override; never rewrite archived episodes or their frozen requests.
    hz = capture.get('rgb_hz', RGB_HZ)
    if isinstance(hz, bool) or hz != RGB_HZ:
        raise ValueError('当前采集协议仅支持 rgb_hz=5')
    if capture.get('sampling_policy', POLICY) != POLICY:
        raise ValueError('不支持的 RGB 采样协议')
    return {'rgb_hz': RGB_HZ, 'sampling_policy': POLICY}


class CaptureSchedule:
    def __init__(self, channels):
        self.channels = tuple(channels)
        self.zero = self.last = None
        self.next_slot = 0
        self.control_samples = 0
        self.max_control_gap_ns = 0
        self.rows = []

    def advance(self, stamp):
        stamp = int(stamp)
        if self.zero is None:
            self.zero = stamp
        if self.last is not None:
            if stamp <= self.last:
                raise RuntimeError('控制时钟重复或倒退，拒绝采集')
            self.max_control_gap_ns = max(self.max_control_gap_ns, stamp-self.last)
        self.last = stamp
        self.control_samples += 1
        return stamp >= self.zero + self.next_slot*PERIOD_NS

    def record(self, image_stamps, phase):
        slot = (self.last-self.zero)//PERIOD_NS
        if slot < self.next_slot:
            raise RuntimeError('未到 RGB 采样时刻，拒绝额外帧')
        if set(image_stamps) != set(self.channels):
            raise RuntimeError('RGB 采样缺少通道')
        row = {'sample_index': len(self.rows), 'slot_index': slot,
               'scheduled_timestamp_ns': self.zero+slot*PERIOD_NS,
               'state_timestamp_ns': self.last, 'phase': phase,
               'image_timestamps_ns': {n:int(image_stamps[n]) for n in self.channels}}
        self.rows.append(row)
        # Anchor to the original clock grid; never drift by scheduling now+0.2,
        # and never create duplicate frames to backfill an overdue slot.
        self.next_slot = slot+1
        return row

    def report(self, saved_times):
        expected = (self.last-self.zero)//PERIOD_NS+1 if self.last is not None else 0
        complete = bool(self.rows) and [r['slot_index'] for r in self.rows] == list(range(expected))
        valid = bool(self.rows)
        sync = bool(self.rows)
        max_delay = max_skew = max_spread = 0
        previous = {}
        for row in self.rows:
            delay = row['state_timestamp_ns']-row['scheduled_timestamp_ns']
            max_delay = max(max_delay, delay)
            valid &= 0 <= delay <= MAX_LATENESS_NS
            stamps = row['image_timestamps_ns']
            spread = max(stamps.values())-min(stamps.values())
            max_spread = max(max_spread, spread)
            sync &= spread <= MAX_IMAGE_STATE_SKEW_NS
            for name, stamp in stamps.items():
                skew = row['state_timestamp_ns']-stamp
                max_skew = max(max_skew, abs(skew))
                valid &= (0 <= skew <= MAX_IMAGE_STATE_SKEW_NS and stamp >= self.zero
                          and (name not in previous or stamp > previous[name]))
                previous[name] = stamp
        matches = set(saved_times) == set(self.channels) and all(
            list(saved_times[n]) == [r['image_timestamps_ns'][n] for r in self.rows]
            for n in self.channels)
        return {'policy': POLICY, 'rgb_hz': RGB_HZ, 'period_ns': PERIOD_NS,
                'origin_timestamp_ns': self.zero, 'end_timestamp_ns': self.last,
                'expected_samples': expected, 'captured_samples': len(self.rows),
                'control_samples': self.control_samples, 'max_control_gap_ns': self.max_control_gap_ns,
                'max_lateness_ns': max_delay, 'allowed_lateness_ns': MAX_LATENESS_NS,
                'max_image_state_skew_ns': max_skew, 'max_fleet_image_spread_ns': max_spread,
                'allowed_image_state_skew_ns': MAX_IMAGE_STATE_SKEW_NS,
                'tail_after_last_capture_ns': self.last-self.rows[-1]['state_timestamp_ns'] if self.rows else None,
                'terminal_frame_policy': 'regular_grid_only; terminal state retained in trajectory and terminal report',
                'sample_index': 'rgb_samples.jsonl',
                'checks': {'rgb_5hz_schedule_complete': bool(complete and matches),
                           'rgb_5hz_timestamps_valid': bool(valid),
                           'rgb_streams_synchronized': bool(sync)}}
