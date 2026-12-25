"
I turn the raw bytes of generated tokens into text that is safe to show.

- A character may be split over several tokens: I keep its first bytes until the rest arrives.
- A stop sequence may be split too: I keep text that could be the start of one until I know.

I pass each piece of text to my block. #flush passes on what I still keep.
"
Class {
	#name : 'AIGeneratedText',
	#superclass : 'Object',
	#instVars : [
		'onText',
		'stopSequences',
		'pendingBytes',
		'pendingText',
		'stopped'
	],
	#category : 'AI-PharoInfer',
	#package : 'AI-PharoInfer'
}

{ #category : 'instance creation' }
AIGeneratedText class >> stoppingAt: aCollection onText: aBlock [

	^ self new
		  setStopSequences: aCollection onText: aBlock;
		  yourself
]

{ #category : 'adding' }
AIGeneratedText >> addBytes: aByteArray [

	| size |
	stopped ifTrue: [ ^ self ].
	pendingBytes := pendingBytes , aByteArray.
	size := self completeSize.
	pendingText := pendingText , (self decode: (pendingBytes first: size)).
	pendingBytes := pendingBytes allButFirst: size.
	self emitSafeText
]

{ #category : 'private' }
AIGeneratedText >> completeSize [
	"How many of the pending bytes form whole characters."

	| size |
	size := pendingBytes size.
	1 to: (size min: 3) do: [ :back |
		| byte length |
		byte := pendingBytes at: size - back + 1.
		byte < 16r80 ifTrue: [ ^ size ].
		byte >= 16rC0 ifTrue: [
			length := byte >= 16rF0
				          ifTrue: [ 4 ]
				          ifFalse: [
					          byte >= 16rE0
						          ifTrue: [ 3 ]
						          ifFalse: [ 2 ] ].
			^ back < length
				  ifTrue: [ size - back ]
				  ifFalse: [ size ] ] ].
	^ size
]

{ #category : 'private' }
AIGeneratedText >> decode: aByteArray [
	"Bytes that are not UTF-8 become replacement characters."

	^ [ aByteArray utf8Decoded ]
		  on: ZnCharacterEncodingError
		  do: [ :error |
			  error return: (String withAll: (aByteArray asArray collect: [ :byte |
						   Character value: (byte < 16r80
								    ifTrue: [ byte ]
								    ifFalse: [ 16rFFFD ]) ])) ]
]

{ #category : 'private' }
AIGeneratedText >> emit: aString [

	aString ifNotEmpty: [ onText value: aString ]
]

{ #category : 'private' }
AIGeneratedText >> emitSafeText [

	| stop keep text |
	stop := self indexOfStop.
	stop > 0
		ifTrue: [
			stopped := true.
			text := pendingText first: stop - 1.
			pendingText := '' ]
		ifFalse: [
			keep := self sizeOfPossibleStop.
			text := pendingText allButLast: keep.
			pendingText := pendingText last: keep ].
	self emit: text
]

{ #category : 'adding' }
AIGeneratedText >> flush [

	| text |
	stopped ifTrue: [ ^ self ].
	text := pendingText , (self decode: pendingBytes).
	pendingText := ''.
	pendingBytes := #[  ].
	self emit: text
]

{ #category : 'private' }
AIGeneratedText >> indexOfStop [
	"Where the first stop sequence starts in the pending text, or 0."

	^ stopSequences inject: 0 into: [ :first :each |
		  | index |
		  index := pendingText findString: each.
		  (index > 0 and: [ first = 0 or: [ index < first ] ])
			  ifTrue: [ index ]
			  ifFalse: [ first ] ]
]

{ #category : 'testing' }
AIGeneratedText >> isStopped [

	^ stopped
]

{ #category : 'initialization' }
AIGeneratedText >> setStopSequences: aCollection onText: aBlock [

	stopSequences := (aCollection ifNil: [ #(  ) ]) reject: [ :each | each isEmptyOrNil ].
	onText := aBlock.
	pendingBytes := #[  ].
	pendingText := ''.
	stopped := false
]

{ #category : 'private' }
AIGeneratedText >> sizeOfPossibleStop [
	"The size of the longest end of the pending text that may be the start of a stop sequence."

	^ stopSequences inject: 0 into: [ :longest :each |
		  | size |
		  size := pendingText size min: each size - 1.
		  [ size > longest and: [ (pendingText last: size) ~= (each first: size) ] ] whileTrue: [ size := size - 1 ].
		  longest max: size ]
]
