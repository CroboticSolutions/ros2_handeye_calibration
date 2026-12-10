"""Offline hand-eye solve (pose fit + robust pixel fit); never writes or applies an active calibration."""
import argparse
import json
from . import calibration_dataset, intrinsic_solver as solver


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset');parser.add_argument('--bootstrap',type=int,default=40)
    parser.add_argument('--output',required=True)
    parser.add_argument('--pose-only',action='store_true',help='stop after the pose fit (solver intrinsic_pose)')
    args=parser.parse_args(argv)
    data=calibration_dataset.load(args.dataset)
    training=[s for s in data['samples'] if s.get('role','training')=='training']
    validation=[s for s in data['samples'] if s.get('role')=='validation']
    robot=[s['robot'] for s in training];tracking=[s['tracking'] for s in training]
    camera=None if args.pose_only else data.get('camera')
    frames=[s.get('frames') or [] for s in training] if camera else None
    report=solver.solve(robot,tracking,frames=frames,camera=camera)
    report['uncertainty']=solver.uncertainty(robot,tracking,report,args.bootstrap,frames=frames,camera=camera)
    if validation:
        report['validation_views']=solver.validation_metrics(
            report,[s['robot'] for s in validation],[s['tracking'] for s in validation],
            [s.get('frames') or [] for s in validation] if camera else None,camera)
    report['acceptance']=solver.evaluate(report)
    with open(args.output,'w') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps({'solver':report['solver'],'views':len(training),'metrics':solver.consistency_metrics(report),
                      'rejected_views':report.get('rejected_views'),'pose_to_reprojection_shift':report.get('pose_to_reprojection_shift'),
                      'uncertainty':report['uncertainty'],'acceptance':report['acceptance']},indent=2))
    return 0 if report['acceptance']['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
