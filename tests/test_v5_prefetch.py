from radar_diffusion import prefetch_v5


def test_adaptive_prefetch_probes_accepts_and_backs_off(monkeypatch):
    available = 8.
    monkeypatch.setattr(prefetch_v5, 'available_ram_gib', lambda: available)
    monkeypatch.setattr(prefetch_v5.AdaptivePrefetch, 'warmup_steps', 0)
    monkeypatch.setattr(prefetch_v5.AdaptivePrefetch, 'window_steps', 2)
    monkeypatch.setattr(prefetch_v5.AdaptivePrefetch, 'ram_check_steps', 1)
    tuner = prefetch_v5.AdaptivePrefetch(6, 4, 4., {'num_workers': 4, 'prefetch_factor': 3})

    def measure(seconds):
        assert tuner.observe(.01, seconds) is None
        return tuner.observe(.01, seconds)

    trial = measure(.20)
    assert trial['reason'] == 'probe'
    assert trial['current'] == dict(num_workers=5, prefetch_factor=3)
    assert measure(.18)['reason'] == 'accepted'
    assert measure(.18)['current'] == dict(num_workers=6, prefetch_factor=4)
    backoff = measure(.18)
    assert backoff['reason'] == 'no_speedup'
    assert backoff['current'] == dict(num_workers=5, prefetch_factor=3)

    available = 3.8
    backoff = measure(.18)
    assert backoff['reason'] == 'low_ram'
    assert backoff['current'] == dict(num_workers=4, prefetch_factor=3)
