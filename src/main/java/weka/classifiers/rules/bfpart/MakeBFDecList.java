package weka.classifiers.rules.bfpart;

import java.util.Enumeration;
import java.util.Random;
import java.util.Vector;

import weka.classifiers.rules.BFPART;
import weka.classifiers.rules.part.ClassifierDecList;
import weka.classifiers.rules.part.MakeDecList;
import weka.classifiers.trees.j48.ModelSelection;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.Utils;

/**
 * Class for handling a BFPART (Best-First PART) decision list.
 *
 * *************************************************************************************<br/>
 * Attention! The visibility of the following members of the class 'MakeDecList' changed 
 *     to 'protected' instead of 'private' in order to use them here:
 * <ul>
 *   <li>protected Vector theRules;</li>
 *   <li>protected double CF = 0.25f;</li>
 *   <li>protected int minNumObj;</li>
 *   <li>protected ModelSelection toSelectModeL;</li>
 *   <li>protected int numSetS = 3;</li>
 *   <li>protected boolean reducedErrorPruning = false;</li>
 *   <li>protected boolean unpruned = false;</li>
 *   <li>protected int m_seed = 1;</li>
 * </ul>
 * Attention! Added <ClassifierDecList> parameter to the 'theRules' generic Vector of
 * the class 'MakeDecList' to avoid the warning ("Vector is a raw type. References to
 * generic type Vector<E> should be parameterized"):
 * <ul><li>protected Vector<ClassifierDecList> theRules;</li></ul>
 *
 * @author Jes&uacute;s M. P&eacute;rez (txus.perez@ehu.eus)
 * @author Igor Ibarguren (igor.ibarguren@ehu.eus) 
 *  <br/>(based on the previous version written in colaboration with Aritz Lasarguren)
 *  <br/>(based on PART.java written by Eibe Frank)
 * @version $Revision: 1.0 $
 */
public class MakeBFDecList extends MakeDecList{

	/** for serialization */
	private static final long serialVersionUID = -4685774761424402258L;

	/**
	 * Constructor for dec list pruned using C4.5 pruning.
	 */
	public MakeBFDecList(ModelSelection toSelectLocModel, double cf, int minNum) {
		super(toSelectLocModel, cf, minNum);
	}

	/**
	 * Builds Best-First dec list.
	 *
	 * @exception Exception if dec list can't be built successfully
	 */
	@Override
	public void buildClassifier(Instances data) throws Exception {

		// can classifier handle the data?
//		getCapabilities().testWithFail(data);

		// remove instances with missing class
		data = new Instances(data);
		data.deleteWithMissingClass();

		ClassifierDecList currentRule;
		double currentWeight;
		Instances oldGrowData, newGrowData;
		theRules = new Vector<ClassifierDecList>();

		oldGrowData = data;
		while (Utils.gr(oldGrowData.numInstances(), 0)) {

			//untreatedLeaves should be empty. Just in case
			BFPART.untreatedLeaves.clear();

			//Set partial tree build indicator to false
			BFPART.isPartialTreeDone = false;

			// TODO Implement the option unpruned of PART
			// TODO Implement the option reducedErrorPruning of PART
			currentRule = new C45PruneableBFDecList(null,toSelectModeL, CF, minNumObj);
			((C45PruneableBFDecList) currentRule).buildRule(oldGrowData);
			((C45PruneableBFDecList) currentRule).setTreated(true);

			//While untreated nodes exist and partial tree is not built
			while(BFPART.untreatedLeaves.size()>0
					&& !BFPART.isPartialTreeDone){
				C45PruneableBFDecList node = null,  son = null;
				Instances nodeData = null;
				int sonNumber;
				UntreatedDecList nextNode = null;

				//Extract first untreated node
				nextNode = BFPART.untreatedLeaves.remove(0);
				node = nextNode.getNode();
				nodeData = nextNode.getData();
				sonNumber = nextNode.getSonNumber();

				//Build subtree from untreated node, mark as tree, and link it with father node
				son = new C45PruneableBFDecList(node,toSelectModeL, CF, minNumObj);
				((C45PruneableBFDecList) son).setTreated(true);
				node.m_sons[sonNumber] = son;
				son.buildRule(nodeData);

				//attempt to collapse newly created node if necessary
				if(son.areAllSonsLeaves()){
					son.pruneAndCheck();
				}
			}

			//Create leafs on all untreated nodes and mark them as treated to simulate All-Leaves option
			while(BFPART.untreatedLeaves.size() > 0){
				UntreatedDecList nextNode = BFPART.untreatedLeaves.remove(0);

				nextNode.getNode().m_sons[nextNode.getSonNumber()] = new C45PruneableBFDecList(nextNode.getNode(),toSelectModeL, CF, minNumObj);
				nextNode.getNode().m_sons[nextNode.getSonNumber()].buildDecList(nextNode.getData(), true);
				((C45PruneableBFDecList) nextNode.getNode().m_sons[nextNode.getSonNumber()]).setTreated(true);
			}

			//Prune partial tree
			((C45PruneableBFDecList) currentRule).prune();


			//
			((C45PruneableBFDecList) currentRule).findHeaviestLeaf();

			//Remove instances covered by the new rule from grow data
			newGrowData = new Instances(oldGrowData, oldGrowData.numInstances());
			Enumeration<Instance> enu = oldGrowData.enumerateInstances();
			while (enu.hasMoreElements()) {
				Instance instance = enu.nextElement();
				currentWeight = currentRule.weight(instance);
				if (Utils.sm(currentWeight, 1)) {
					instance.setWeight(instance.weight() * (1 - currentWeight));
					newGrowData.add(instance);
				}
			}
			newGrowData.compactify();
			oldGrowData = newGrowData;

			//Add rule to rule-set
			theRules.addElement(currentRule);
		}
	}
}
