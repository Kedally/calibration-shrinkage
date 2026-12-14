import unittest
import torch
from sequential_lora import Adapter
class AdapterTest(unittest.TestCase):
 def test_zero_initialization_and_merge(self):
  torch.manual_seed(0)
  base=torch.nn.Linear(9,7)
  for p in base.parameters():p.requires_grad_(False)
  old=base.weight.detach().clone();a=Adapter(base);x=torch.randn(4,9)
  torch.testing.assert_close(a(x),base(x))
  loss=a(x).square().mean();loss.backward()
  self.assertIsNone(base.weight.grad)
  self.assertGreater(a.b.grad.abs().sum().item(),0)
  with torch.no_grad():a.b.add_(-.1*a.b.grad);before=a(x)
  merged=a.merge()
  torch.testing.assert_close(merged(x),before)
  self.assertGreater((merged.weight-old).abs().sum().item(),0)
if __name__=='__main__':unittest.main()
