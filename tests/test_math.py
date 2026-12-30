import unittest
import numpy as np
class CompositionTest(unittest.TestCase):
    def test_ordered_affine_composition(self):
        rng=np.random.default_rng(2026)
        a,b=rng.normal(size=(5,5)),rng.normal(size=(5,5))
        p,q,x=(rng.normal(size=5) for _ in range(3))
        np.testing.assert_allclose(b@(a@x+p)+q,(b@a)@x+b@p+q)
        self.assertFalse(np.allclose(b@a,a@b))
    def test_two_calls_equal_four(self):
        rng=np.random.default_rng(42);a=rng.normal(size=(8,8))/8;p=rng.normal(size=8)
        x=rng.normal(size=8);y=x.copy()
        for _ in range(4): y=a@y+p
        z=x.copy()
        for _ in range(2):z=a@a@z+(a+np.eye(8))@p
        np.testing.assert_allclose(y,z)
if __name__=="__main__": unittest.main()
