package weka.classifiers.rules.bfpart;

import java.util.Comparator;

import weka.core.Utils;

/**
 * Class for comparing two untreated nodes (UntreatedDecList) in order to sort them.
 *
 * @author Igor Ibarguren (igor.ibarguren@ehu.eus)
 * @version $Revision: 1 $
 */
public class EntropyComparator implements Comparator<UntreatedDecList>{

	 /**
	   * Builds the partial tree without hold out set.
	   *
	   * @exception Exception if something goes wrong
	   */
	@Override
	public int compare(UntreatedDecList one, UntreatedDecList two) {
		if(Utils.gr(one.getChoiceCriteriaValue(), two.getChoiceCriteriaValue())){
			return 1;
		} else if(Utils.sm(one.getChoiceCriteriaValue(), two.getChoiceCriteriaValue())){
			return -1;
		} else{
			if(Utils.sm(one.getNode().getNodeIndex(), two.getNode().getNodeIndex())){
				return -1;
			}
			else if(Utils.gr(one.getNode().getNodeIndex(), two.getNode().getNodeIndex())){
				return 1;
			}
			else{
				if(Utils.sm(one.getSonNumber(), two.getSonNumber())){
					return -1;
				}
				else{
					return 1;
				}
			}
		}
	}
}
