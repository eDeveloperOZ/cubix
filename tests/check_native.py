import sys

import numpy as np
import cubix


for count in [1, 4]:
    with cubix.make("JointReach", scene=sys.argv[1], num_envs=count) as env:
        q = env.reset()
        initial = q.copy()
        for i in range(60):
            q, rewards, done, truncated, info = env.step(env.task.expert(q, env.goals))
            assert done.all() == (i == 59) and not truncated.any()
        assert info["success"].all()
        np.testing.assert_array_equal(env.reset(), initial)
        print(count, "worlds passed, including reset")
