"""Pure protocol tests; these are NOT model accuracy evidence."""
import copy
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_instruction import InstructionError, parse_proposal
from visual_instruction_stages import assemble, masked_route_instruction, strict_json, validate_language
from test_visual_instruction import request


def language():
    return {'action':'bypass','target_phrase':'左侧房屋','target_category':'building','target_relation':'left','formation_requirement':'maintain_current'}


class StageTests(unittest.TestCase):
    def test_target_span_removed_before_direction_model(self):
        self.assertEqual(masked_route_instruction('编队绕过左侧房屋',language()),'编队绕过【TARGET】')
        self.assertEqual(masked_route_instruction('从右边绕过左侧房屋',language()),'从右边绕过【TARGET】')

    def test_nonliteral_target_and_extra_fields_rejected(self):
        for value in ({**language(),'target_phrase':'右侧房屋'},{**language(),'world_position':[1,2,3]}):
            with self.assertRaises(InstructionError):validate_language(value,'绕过左侧房屋')

    def test_model_cannot_replace_unhandled_action_with_a_prerequisite(self):
        for instruction, action in [('给左侧房屋涂色','approach'),
                                    ('给左侧房屋拍照后发送图片','observe'),
                                    ('绕过左侧房屋后观察车辆','bypass'),
                                    ('不要靠近左侧房屋','approach')]:
            with self.subTest(instruction=instruction), self.assertRaises(InstructionError):
                validate_language({**language(), 'action':action}, instruction)
        value={**language(), 'action':'unsupported'}
        self.assertEqual(validate_language(value,'给左侧房屋涂色'),value)

    def test_exact_model_pixel_conversion_and_ref_binding(self):
        p=assemble(language(),{'route_side':'unspecified','route_phrase':None},
            [{'bbox_2d':[40,0,420,350],'label':'test fixture'}],request()['reference_view'],(840,448))
        self.assertEqual(p['candidates'][0]['bbox_xyxy'],[40/840,0,0.5,350/448])
        self.assertEqual(p['candidates'][0]['vehicle_name'],'Drone1')
        self.assertEqual(parse_proposal(json.dumps(p),request()),p)

    def test_multiple_matches_require_clarification(self):
        boxes=[{'bbox_2d':[1,1,10,10],'label':'a'},{'bbox_2d':[30,30,40,40],'label':'b'}]
        p=assemble(language(),{'route_side':'unspecified','route_phrase':None},boxes,request()['reference_view'],(100,100))
        self.assertEqual(p['status'],'ambiguous');self.assertIsNone(p['selected_candidate_id'])

    def test_empty_boxes_never_invent_target(self):
        p=assemble(language(),{'route_side':'unspecified','route_phrase':None},[],request()['reference_view'],(100,100))
        self.assertEqual(p['status'],'not_visible');self.assertEqual(p['candidates'],[])

    def test_missing_reference_does_not_select_a_drone(self):
        p=assemble(language(),{'route_side':'unspecified','route_phrase':None},[],None,None)
        self.assertEqual(p['status'],'ambiguous');self.assertEqual(p['candidates'],[])

    def test_no_clamping_scale_guessing_or_extra_truth(self):
        for b in ([1,1,120,120],[1,1,0,30],[1,1,float('nan'),10],[True,0,4,4],[0,0,1,1,2]):
            with self.subTest(b=b),self.assertRaises(InstructionError):
                assemble(language(),{'route_side':'unspecified','route_phrase':None},[{'bbox_2d':b,'label':'x'}],request()['reference_view'],(100,100))
        with self.assertRaises(InstructionError):
            assemble(language(),{'route_side':'left','route_phrase':None},[],None,None)

    def test_no_markdown_salvage_or_nonfinite_json(self):
        for raw in ('```json\n[]\n```','{"x":1,"x":2}','[NaN]'):
            with self.assertRaises(InstructionError):strict_json(raw)


if __name__=='__main__':unittest.main()
