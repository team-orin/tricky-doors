import unittest
from unittest.mock import Mock, patch
import numpy as np
from models import vlm_agent as v, tool_feedback as tf
from evaluation import metrics


class Feedback(unittest.TestCase):
    def test_grounding(self):
        for label,tool in [('tied rope','knife'),('brass screws','screwdriver'),('cobwebs','broom')]:
            for x,y in [(178,392),(766,520)]:
                f=[('empty',250,400),(label,x,y)]
                self.assertIsNone(tf.discover(f,{1:tool},v._TOOL_ONTOLOGY,lambda *_:True))
                plan=tf.discover(f,{4:tool},v._TOOL_ONTOLOGY,lambda *_:False)
                self.assertEqual((plan['slot'],plan['x'],plan['y']),(4,x,y))

    def test_local_evidence(self):
        a=np.zeros((500,800,3),np.uint8)
        b=a.copy()
        b[205:240,380:440]=200
        verify=Mock(return_value={'effect':'confirmed','evidence':'rope split'})
        self.assertEqual(tf.compare(a,b,a,[400,250],verify)[0],"no_effect")
        self.assertEqual(tf.compare(a,a,b,[400,250],verify)[0],"uncertain")
        verify.assert_not_called()
        self.assertEqual(tf.compare(a,b,b,[400,250],verify)[0],"confirmed")
        verify.side_effect=TimeoutError()
        self.assertEqual(tf.compare(a,b,b,[400,250],verify)[0],"uncertain")

    def test_delayed_check(self):
        s=v.VLMSession("test")
        sc=v.VLMScene("S00",[50]*576)
        s.scenes[sc.id]=sc
        s.last_meta=dict(kind="use_item",scene=sc.id,slot=1,norm_pt=(500,500))
        s.pre_use_bgr=np.full((500,800,3),50,np.uint8)
        s.last_inv_count=1
        frame=s.pre_use_bgr.copy()
        frame[0:10]=0
        obs=dict(id="test/2",size=[800,500],inventory=[],previous=dict(
            policy="models.vlm_agent:decide",action=dict(op="tap",xy=[400,250])))
        with patch.object(v,"_get_session",return_value=s),patch.object(v,"get_api_key",return_value="stub"), \
             patch.object(v,"_call_gemini") as api,patch.object(v,"_read_local_top_narration",return_value=""), \
             metrics.measure("live",persist=False) as m:
            self.assertEqual(v._decide(obs,frame)["op"],"wait")
            v._process_previous(s,obs,frame,sc,0,800,500)
            self.assertEqual(m.tables['ToolChecks'][0]['result'],'no_effect')
            self.assertFalse(s.item_consumed_alert)
            self.assertIn((1,500,500),sc.dead_uses)
            api.assert_not_called()


    def test_independent_probe(self):
        st=v.VLMSession("new")
        st.verified_inv={3:"unfamiliar tool"}
        scene=v.VLMScene("S05",[],clues=["stale assertion"])
        args=(st,scene,np.zeros((360,640,3),np.uint8),{3},"", "stub",640,360,(110,90,350,210))
        answer=dict(slot=3,x=430,y=460,target="blocked inlet",expected_effect="open inlet")
        with patch.object(v,"_call_gemini",return_value=answer) as call:
            plan=v._fresh_tool_plan(*args)
            self.assertNotIn("stale assertion",call.call_args.args[3])
            self.assertEqual(plan["action_type"],"use_item")
            self.assertIsNone(v._fresh_tool_plan(*args))
            call.assert_called_once()
            for invalid in [dict(slot=1),dict(x=980),dict(y=-1)]:
                st.tool_probes.clear()
                call.return_value={**answer,**invalid}
                self.assertIsNone(v._fresh_tool_plan(*args))

    def test_rejected_plan_never_selects_slot(self):
        st = v.VLMSession("retry")
        scene = v.VLMScene("S03", [], dead_uses=[(0, 410, 350)])
        plan = dict(action_type="use_item", slot=0, x=425, y=341)
        action = v._plan_to_action(st, {"id":"retry/1"}, np.zeros((900,1600,3),np.uint8),
                                   scene, plan, 1600, 900, {0:(512,840)}, False)
        self.assertIsNone(action)
        self.assertIsNone(st.pending_step2)
