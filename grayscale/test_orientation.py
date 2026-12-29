import unittest
import numpy as np
from .orientation import assign_orientation,calibrate_fraction,reject_gray_head_conflicts


class OrientationTests(unittest.TestCase):
    def points(self,n=150):
        x=np.linspace(-14,86,100)
        p=np.tile(np.c_[x,np.zeros(100)].astype(np.float32),(n,1,1))
        p[:,:,1]+=np.sin(np.arange(n)[:,None]/20)*.5
        return p

    def test_recovers_local_reversal(self):
        truth=self.points();observed=truth.copy();observed[60:]=observed[60:,::-1]
        corrected,info=assign_orientation(observed,.14,[0,0],100)
        np.testing.assert_allclose(corrected,truth)
        self.assertEqual(info['transitions'].tolist(),[60])
        self.assertFalse(info['strong_conflict'].any())

    def test_head_identity_survives_tracking_jump(self):
        truth=self.points();truth[60:,0:100,0]+=12
        corrected,info=assign_orientation(truth,.14,[0,0],100)
        np.testing.assert_allclose(corrected,truth)
        self.assertFalse(info['reversed'].any())

    def test_fraction_calibration_does_not_assume_global_direction(self):
        p=self.points();p[40:]=p[40:,::-1]
        q,_=calibrate_fraction(p,np.arange(len(p)),np.array([0,0]))
        self.assertAlmostEqual(q,.14)

    def test_uninformative_tracking_preserves_sequence_correspondence(self):
        p=self.points();p[50:100,:,1]+=100
        _,info=assign_orientation(p,.14,[0,0],100)
        self.assertFalse(info['reversed'].any())
        self.assertTrue(info['ambiguous'][60:90].all())

    def test_gray_drift_cannot_override_confirmed_head(self):
        initial=self.points(5);candidate=initial.copy();candidate[2]=candidate[2,::-1]
        fixed,rejected=reject_gray_head_conflicts(candidate,initial,np.zeros(5,bool),14,[0,0])
        self.assertEqual(np.where(rejected)[0].tolist(),[2])
        np.testing.assert_array_equal(fixed,initial)
        self.assertFalse(np.array_equal(candidate[2],initial[2]))


if __name__=='__main__':unittest.main()
