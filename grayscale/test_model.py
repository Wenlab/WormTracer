import unittest
import numpy as np
import torch
from .model import AdaptiveTemplate, straighten, render_pixels, fit_block
from .preprocessing import foreground, preprocess, threshold_gray


class ModelTests(unittest.TestCase):
    def test_threshold_retains_gray(self):
        top=np.array([[0,2,3,5,6,91]],np.uint8)
        np.testing.assert_array_equal(threshold_gray(top,2),[[0,0,3,5,6,91]])
        np.testing.assert_array_equal(threshold_gray(top,5),[[0,0,0,0,6,91]])
        np.testing.assert_array_equal(preprocess(top,'raw'),top)

    def test_template_chronology_and_freeze(self):
        template=AdaptiveTemplate()
        self.assertIsNone(template.snapshot())
        a=np.ones((100,49),np.float32)*.3
        template.update(a,4,True)
        old=template.snapshot()
        template.update(a+1,5,False)
        np.testing.assert_array_equal(old,template.snapshot())
        self.assertEqual(template.last_frame,4)
        template.update(a+.1,6,True)
        self.assertTrue(np.all(template.snapshot()>old))
        np.testing.assert_array_equal(old,a)
        with self.assertRaises(ValueError): template.update(a,3,True)

    def test_signed_straightening(self):
        im=np.tile(np.arange(80,dtype=np.uint8)[:,None],(1,80))
        pts=np.c_[np.linspace(10,60,100),np.ones(100)*40].astype(np.float32)
        strip,_=straighten(im,pts,np.ones(100)*5)
        self.assertTrue(np.all(strip[:,-1]>strip[:,0]))
        rev,_=straighten(im,pts[::-1],np.ones(100)*5)
        np.testing.assert_allclose(strip,rev[::-1,::-1],atol=1e-5)

    def test_renderer_gradient_and_registration(self):
        device='cuda' if torch.cuda.is_available() else 'cpu'
        t=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
        true=np.c_[np.linspace(15,65,100),np.ones(100)*40].astype(np.float32)[None]
        yy,xx=np.mgrid[29:52,8:73]
        pix=np.c_[xx.ravel(),yy.ravel()].astype(np.float32)[None]
        u=np.linspace(-1.6,1.6,49)
        s=np.linspace(0,1,100)
        tex=(np.exp(-u[None]**2*2)*(.5+.2*np.sin(12*s[:,None])))[None,None].astype(np.float32)
        rad=np.ones(100,np.float32)*5
        bg=np.zeros(pix.shape[:2],np.float32)
        with torch.no_grad(): obs,_=render_pixels(t(true),t(pix),t(tex),t(rad),t(bg))
        initial=true.copy();initial[...,1]+=2.5
        variable=t(initial).requires_grad_()
        pred,_=render_pixels(variable,t(pix),t(tex),t(rad),t(bg))
        (pred-obs).square().mean().backward()
        self.assertTrue(torch.isfinite(variable.grad).all())
        self.assertGreater(float(variable.grad.abs().sum()),0)
        fitted,record=fit_block(initial,np.array([False]),pix,obs.cpu().numpy(),tex[:,0],rad,bg,
                                .15,[25,40],steps=100,lr=.08,device=device)
        self.assertLess(record['final_loss'],record['initial_loss']*.7)
        self.assertLess(np.mean((fitted-true)**2),np.mean((initial-true)**2)*.5)

    def test_reliable_pose_is_fixed(self):
        p=np.zeros((1,100,2),np.float32);p[0,:,0]=np.arange(100)
        fitted,meta=fit_block(p,np.array([True]),None,None,None,None,None,.15,[0,0])
        np.testing.assert_array_equal(fitted,p)
        self.assertEqual(meta['iterations'],0)


if __name__=='__main__': unittest.main()
