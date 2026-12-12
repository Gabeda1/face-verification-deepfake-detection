from decisions import verdict,finish,turn_offset
import unittest
class Checks(unittest.TestCase):
    def test_random_sequence(self):
        from decisions import challenge_result
        for step in (2,3):
            frames=[dict(scores=(.92,.02,.999),shift=x) for x in [0,.25,-.28,-.28]]
            frames[step]["shift"]=.01
            self.assertEqual(challenge_result(frames,step),"Accept")
            self.assertIn("liveness",challenge_result(frames,5-step))
            frames[step]["scores"]=(.95,.90,0)
            self.assertIn("fake",challenge_result(frames,step))
            with self.assertRaises(ValueError):
                challenge_result(frames[:3],step)

    def test_saved(self):
        trial=(0.7034307718276978,0.00007260355050675571,0.9994083642959595)
        self.assertIn("SigLIP",verdict(*trial,saved=True))
        self.assertEqual(verdict(.9148,.000020,.999772),"Accept")
        self.assertEqual(verdict(.965,.000881,.000001,saved=True),"Accept")
        self.assertIn("SigLIP",verdict(.85,.1,.99,saved=True))
        self.assertEqual(verdict(.85,.1,.989,saved=True),"Accept")
        self.assertIn("portrait",verdict(-.0268,.999844,.000671,saved=True))
        self.assertIn("wrong",verdict(.3573,.005720,.000012,saved=True))

    def test_rules(self):
        good=(.70,.499,1.)
        fake=(.91,.5,.001)
        wrong=(.699,.01,.01)
        self.assertEqual(verdict(*good),"Accept")
        self.assertIn("fake",verdict(*fake))
        self.assertIn("wrong",verdict(*wrong))
        for x,y in [(.12,-.12),(-.885,1.080)]:
            self.assertEqual(finish(good,good,x,y),"Accept")
        for x,y in [(0,0),(.5,.5),(-.119,.3),(.8,0)]:
            self.assertIn("liveness",finish(good,good,x,y))
        self.assertIn("fake",finish(good,fake,.2,-.2))
        self.assertIn("wrong",finish(wrong,good,.2,-.2))
        with self.assertRaises(ValueError):
            verdict(.9,float('nan'),0)
        with self.assertRaises(ValueError):
            turn_offset([(0,0),(0,0),(1,0)])
if __name__=="__main__":
    unittest.main()
