package weka.classifiers.rules.bfpart;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import weka.classifiers.rules.BFPART;
import weka.classifiers.rules.part.C45PruneableDecList;
import weka.classifiers.rules.part.ClassifierDecList;
import weka.classifiers.trees.j48.C45Split;
import weka.classifiers.trees.j48.ClassifierSplitModel;
import weka.classifiers.trees.j48.Distribution;
import weka.classifiers.trees.j48.ModelSelection;
import weka.classifiers.trees.j48.NoSplit;
import weka.classifiers.trees.j48.Stats;
import weka.core.ContingencyTables;
import weka.core.Instances;
import weka.core.Utils;

public class C45PruneableBFDecList extends C45PruneableDecList{
	/** for serialization */
	private static final long serialVersionUID = 3074703169493846794L;

	/** node index counter for debugging */
	private static int nodeIndex = 1;

	/** unique node index for debugging */
	private int m_nodeIndex;

	/** reference to parent node */
	private C45PruneableBFDecList m_parent = null;

	private boolean treated = false;

	/**
	 * Constructor for pruneable tree structure. Stores reference
	 * to associated training data at each node.
	 *
	 * @param toSelectLocModel selection method for local splitting model
	 * @param cf the confidence factor for pruning
	 * @param minNum the minimum number of objects in a leaf
	 * @exception Exception if something goes wrong
	 */
	public C45PruneableBFDecList(C45PruneableBFDecList parent,ModelSelection toSelectLocModel, double cf,
			int minNum) throws Exception {
		super(toSelectLocModel, cf, minNum);
		m_nodeIndex = C45PruneableBFDecList.getNewNodeIndex();
		m_parent = parent;
	}
	/**
	 * Returns a unique node index
	 *
	 * @return node index
	 */
	private static synchronized int getNewNodeIndex(){
		return nodeIndex++;
	}

	/**
	 * Builds the partial Best-First tree without hold out set.
	 * @param data Training data
	 * @param leaf Flag whether node should directly be turned into leaf
	 * @exception Exception if something goes wrong
	 */
	@Override
	public void buildDecList(Instances data, boolean leaf) throws Exception {

		Instances[] localInstances;
		int i, j;
		double sumOfWeights;

		NoSplit noSplit;

		m_train = new Instances(data);
		m_test = null;
		m_isLeaf = false;
		m_isEmpty = false;
		m_sons = null;
		indeX = 0;


		sumOfWeights = data.sumOfWeights();
		noSplit = new NoSplit(new Distribution(data));


		if (leaf) {
			//If node is to be turned into a leaf node, do so.
			m_localModel = noSplit;
		} else {
			//Otherwise create split model
			m_localModel = m_toSelectModel.selectModel(data);
		}

		if (m_localModel.numSubsets() > 1) {	    	
			
			boolean isThereAnyNewUntreatedNode = false;
			ClassifierSplitModel childModel = null;
			List<UntreatedDecList> tempList = null;
			double entropy;
			
			m_sons = new ClassifierDecList[m_localModel.numSubsets()];	
			localInstances = m_localModel.split(data);
			data = null;

			tempList = new ArrayList<UntreatedDecList>();

			
			for(i=0;i<m_localModel.numSubsets();i++){
				//For each subset
				
				if (Utils.sm(localModel().distribution().perBag(i), m_minNumObj)) {
					//If node is too small, assign greatest possible entropy so it is treated last and add to tempList
					tempList.add(new UntreatedDecList(m_parent,this,i,Double.MAX_VALUE,localInstances[i]));
					isThereAnyNewUntreatedNode = true;
				}
				else {
					childModel = m_toSelectModel.selectModel(localInstances[i]);
					if(childModel instanceof NoSplit){
						//If model says NoSplit, determine if it is because node is pure or not worth splitting
						boolean pureNode;

						pureNode = childModel.distribution().actualNumClasses() == 1;

						if(pureNode){
							//If node pure, assign greatest possible entropy so it is treated last and add to tempList
							UntreatedDecList aux = new UntreatedDecList(m_parent,this,i,Double.MAX_VALUE,localInstances[i]);
							tempList.add(aux);
							isThereAnyNewUntreatedNode = true;
						}
						else{
							//Otherwise compute actual entropy of the node and add to tempList
							entropy = 0;

							for (j = 0; j < localModel().distribution().numClasses(); j++) {
								entropy -= m_splitCrit.logFunc(localModel().distribution().
										perClassPerBag(i,j));
							}
							entropy += m_splitCrit.logFunc(localModel().distribution().
									perBag(i));
							entropy /= localModel().distribution().perBag(i);

							tempList.add(new UntreatedDecList(m_parent,this,i,entropy,localInstances[i]));
							isThereAnyNewUntreatedNode = true;		
						}
					}
					else{
						//If node can be split compute actual entropy of the node and add to tempList
						entropy = 0;	

						for (j = 0; j < localModel().distribution().numClasses(); j++) {
							entropy -= m_splitCrit.logFunc(localModel().distribution().
									perClassPerBag(i,j));
						}
						entropy += m_splitCrit.logFunc(localModel().distribution().
								perBag(i));
						entropy /= localModel().distribution().perBag(i);

						UntreatedDecList newUntreatedNode = new UntreatedDecList(m_parent,this,i,entropy,localInstances[i]);
						tempList.add(newUntreatedNode);
						isThereAnyNewUntreatedNode = true;
					}
				}		
			}
			if(isThereAnyNewUntreatedNode){
				//If there are new untreated nodes add to global list and sort list according to entropy, placing those with smaller entropy first
				BFPART.untreatedLeaves.addAll(tempList);
				try{
					Collections.sort(BFPART.untreatedLeaves,new EntropyComparator());
				}
				catch(IllegalArgumentException iaex){
					iaex.printStackTrace();
					System.out.println(BFPART.untreatedLeaves);
					throw iaex;
				}

			}

			if(isThereAnyNewUntreatedNode){

			}
			else{
				//If there are no new untreated sons attempt to collapse
				if(areAllSonsLeaves()){
					pruneAndCheck();
				}
			}

		} else {
			//Directly turn node into leaf
			m_isLeaf = true;
			if (Utils.eq(sumOfWeights, 0)) {
				m_isEmpty = true;
			}
		}
	}

	/**
	 * Creates a new subtree
	 * @param data training data
	 * @param leaf Flag whether node should directly be turned into leaf
	 */
	@Override
	public ClassifierDecList getNewDecList(Instances data, boolean leaf)
			throws Exception {

		C45PruneableBFDecList newDecList = new C45PruneableBFDecList(this,m_toSelectModel,
				CF, m_minNumObj);

		newDecList.buildDecList(data, leaf);
		newDecList.setTreated(true);

		return newDecList;
	}



	/**
	 * Recursively finds the leaf node with the greatest weight.
	 *
	 * @return node index
	 */
	public void findHeaviestLeaf(){
		indeX = chooseLastIndex();
		if(!m_isLeaf){
			((C45PruneableBFDecList)m_sons[indeX]).findHeaviestLeaf();
		}
		else{

		}

	}

	/**
	 * Checks if all sons of the current node are leaves
	 * 
	 *  @return if all sons of the current node are leaves
	 */
	public boolean areAllSonsLeaves(){
		boolean allLeaves;
		allLeaves = true;
		if(!m_isLeaf){
			for(int i=0;i<m_sons.length && allLeaves;i++){
				allLeaves = m_sons[i]!=null && m_sons[i].m_isLeaf;
			}
		}
		return allLeaves;
	}

	/**
	 * Attempts to collapse the tree
	 * and marks the partial tree as built if necessary
	 * 
	 */
	public void pruneAndCheck(){
		pruneEnd();
		if(m_isLeaf){
			if(m_parent != null){
				if(m_parent.areAllSonsLeaves()){
					m_parent.pruneAndCheck();
				}else{

				}
			}
			else{

			}

		}
		else{
			BFPART.isPartialTreeDone = true;
		}
	}
	/**
	 * Determines the branch where the heaviest node can be found.
	 *
	 * @return branch with the heaviest leaf node
	 */
	public int chooseLastIndex() {

		int minIndex = 0;
		double estimated, min = Double.MAX_VALUE;

		if (!m_isLeaf) {
			for (int i = 0; i < m_sons.length; i++) {
				if (((C45PruneableBFDecList)son(i)).isTreated()) {
					if (Utils.grOrEq(localModel().distribution().perBag(i), m_minNumObj)) {
						estimated = ((C45PruneableBFDecList)son(i)).getSizeOfBranch();
						if (Utils.sm(estimated, min)) {
							min = estimated;
							minIndex = i;
						}
					}
				}     
			}
		}

		return minIndex;
	}
	/**
	 * Computes the size of a branch
	 * 
	 * @return size of the branch
	 */
	protected double getSizeOfBranch() {
		if (m_isLeaf) {
			return -localModel().distribution().total();
		} else {

			double min = Double.MAX_VALUE;
			for(int i=0;i<m_sons.length;i++){
				if(((C45PruneableBFDecList)son(i)).isTreated()){
					double sizeOfThisBranch = ((C45PruneableBFDecList)son(i)).getSizeOfBranch();
					if(Utils.gr(min,sizeOfThisBranch)){
						min = sizeOfThisBranch;
					}
				}
			}
			return min;

		}
	}

	/**
	 * Prunes the tree as C4.5 does if necessary
	 * 
	 * @exception Exception if error occurs when pruning the tree
	 */
	public void prune() throws Exception {

		double errorsLargestBranch;
		double errorsLeaf;
		double errorsTree;
		int indexOfLargestBranch;
		C45PruneableBFDecList largestBranch;
		int i;

		if (!m_isLeaf){
			// Prune all subtrees.
			for (i=0;i<m_sons.length;i++)
				((C45PruneableBFDecList)son(i)).prune();

			// Compute error for largest branch
			indexOfLargestBranch = localModel().distribution().maxBag();

			errorsLargestBranch = ((C45PruneableBFDecList)son(indexOfLargestBranch)).
					getEstimatedErrorsForBranch((Instances)m_train);


			// Compute error if this Tree would be leaf
			errorsLeaf = 
					getEstimatedErrorsForDistribution(localModel().distribution());

			// Compute error for the whole subtree
			errorsTree = getEstimatedErrors();

			// Decide if leaf is best choice.

			if (Utils.smOrEq(errorsLeaf,errorsTree+0.1) &&
					Utils.smOrEq(errorsLeaf,errorsLargestBranch+0.1)){
				// Free son Trees
				m_sons = null;
				m_isLeaf = true;

				// Get NoSplit Model for node.
				m_localModel = new NoSplit(localModel().distribution());
				return;
			}

			// Decide if largest branch is better choice
			// than whole subtree.
			if (Utils.smOrEq(errorsLargestBranch,errorsTree+0.1)){
				largestBranch = (C45PruneableBFDecList)son(indexOfLargestBranch);
				m_sons = largestBranch.m_sons;
				m_localModel = largestBranch.localModel();
				m_isLeaf = largestBranch.m_isLeaf;
				newDistribution(m_train);
				prune();
			}
		}
	}

	/**
	 * Computes estimated errors for tree.
	 * 
	 * @return the estimated errors
	 */
	private double getEstimatedErrors(){

		double errors = 0;
		int i;

		if (m_isLeaf)
			return getEstimatedErrorsForDistribution(localModel().distribution());
		else{
			for (i=0;i<m_sons.length;i++){
				if(son(i) != null)
					errors = errors+((C45PruneableBFDecList)son(i)).getEstimatedErrors();
			}
			return errors;
		}
	}

	/**
	 * Computes estimated errors for one branch.
	 *
	 * @param data the data to work with
	 * @return the estimated errors
	 * @throws Exception if something goes wrong
	 */
	private double getEstimatedErrorsForBranch(Instances data) 
			throws Exception {

		Instances [] localInstances;
		double errors = 0;
		int i;

		if (m_isLeaf){
			return getEstimatedErrorsForDistribution(new Distribution(data));
		}
		else{
			Distribution savedDist = localModel().distribution();
			localModel().resetDistribution(data);
			localInstances = (Instances[])localModel().split(data);
			localModel().m_distribution = savedDist;
			for (i=0;i<m_sons.length;i++){
				if(son(i) != null){
					errors = errors+
							((C45PruneableBFDecList)son(i)).getEstimatedErrorsForBranch(localInstances[i]);
				}
			}

			return errors;
		}
	}

	/**
	 * Computes estimated errors for leaf.
	 * 
	 * @param theDistribution the distribution to use
	 * @return the estimated errors
	 */
	private double getEstimatedErrorsForDistribution(Distribution 
			theDistribution){


		if (Utils.eq(theDistribution.total(),0)){
			return 0;
		}
		else
		{
			return theDistribution.numIncorrect()+
					Stats.addErrs(theDistribution.total(),
							theDistribution.numIncorrect(),(float) CF);
		}

	}

	/**
	 * Creates a new distribution.
	 * 
	 * @param data training data
	 * @throws Exception
	 */
	private void newDistribution(Instances data) throws Exception {

		Instances [] localInstances;

		localModel().resetDistribution(data);
		m_train = data;
		if (!m_isLeaf){
			localInstances = 
					(Instances [])localModel().split(data);
			for (int i = 0; i < m_sons.length; i++){
				if(son(i) != null){
					((C45PruneableBFDecList)son(i)).newDistribution(localInstances[i]);
				}

			}
		} else {

			// Check whether there are some instances at the leaf now!
			if (!Utils.eq(data.sumOfWeights(), 0)) {
				m_isEmpty = false;
			}
		}
	}

	/**
	 * Creates a String with a printable tree. For debugging purposes
	 *
	 * @return a string containing the tree
	 */
	public String getSubtree(){
		return getSubtree(0);
	}

	/**
	 * Creates a String with a printable subtree. For debugging purposes
	 *
	 * @param level indentation level
	 * @return a string containing the subtree
	 */
	public String getSubtree(int level){
		StringBuffer buffer = null;
		StringBuffer tabs = null;

		buffer = new StringBuffer();
		tabs = new StringBuffer();
		for(int i=0;i<level;i++)
			tabs.append("|\t");



		if(!m_isLeaf){

			C45Split split = (C45Split) m_localModel;



			for(int i=0;i<m_sons.length;i++){
				buffer.append(tabs.toString());
				buffer.append(String.format("(%d)",m_nodeIndex));
				buffer.append(split.leftSide(m_train));
				buffer.append(split.rightSide(i,m_train));
				buffer.append("\n");
				if(m_sons[i]!=null) buffer.append(((C45PruneableBFDecList)m_sons[i]).getSubtree(level+1));
			}
		}
		else{
			if(isTreated()){
				buffer.append("(leaf,treated)");
			}
			else{
				buffer.append("(leaf,untreated)");
			}
		}
		return buffer.toString();
	}

	/**
	 * Overrides the buildRule method from ClassifierDecList
	 * as that method cleans up node content. Removing the training data
	 * necessary for the pruning process
	 * 
	 * @param data Training data
	 */
	@Override
	public void buildRule(Instances data) throws Exception {
		buildDecList(data, false);
	}

	public int getNodeIndex() {
		return m_nodeIndex;
	}

	public boolean isTreated() {
		return treated;
	}

	public void setTreated(boolean treated) {
		this.treated = treated;
	}

}
